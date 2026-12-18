"""RVC GAN training loop with resume, cancellation, metrics and lightweight export."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from backend.config import (
    PRETRAINED_V1_DIR,
    PRETRAINED_V2_DIR,
    WEIGHTS_DIR,
)
from backend.core.errors import JobCancelled
from backend.core.experiments import (
    exp_dir_for,
    load_config,
    read_experiment,
    save_config,
    update_experiment,
)
from backend.core.runtime import select_device
from backend.rvc import commons
from backend.rvc.checkpoint import save_training_model
from backend.rvc.configs import (
    checkpoint_list_to_config,
    config_to_checkpoint_list,
    get_config_template,
    make_pretrained_filenames,
)
from backend.rvc.models import SYNTHESIZER_CLASSES
from backend.rvc.modules import MultiPeriodDiscriminator, MultiPeriodDiscriminatorV2
from backend.rvc.trainer.losses import (
    discriminator_loss,
    feature_loss,
    generator_loss,
    kl_loss,
)
from backend.rvc.trainer.mel import (
    mel_spectrogram_torch,
    spec_to_mel_torch,
    spectrogram_torch,
)

logger = logging.getLogger(__name__)

Logger = Callable[[str], None]
Progress = Callable[[float, str], None]
StopCheck = Callable[[], bool]


def _amp_autocast(enabled: bool, device_type: str):
    try:
        return torch.amp.autocast(device_type=device_type, enabled=enabled)
    except Exception:
        if device_type == "cuda":
            return torch.cuda.amp.autocast(enabled=enabled)
        return contextlib.nullcontext()


def _make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=enabled)


class RvcTrainingDataset(Dataset):
    """Segments prepared by :func:`preprocess_experiment`."""

    def __init__(self, exp_dir: Path, config: dict[str, Any], log: Logger | None = None):
        self.exp_dir = exp_dir
        self.config = config
        data = config["data"]
        self.sr = int(data["sampling_rate"])
        self.hop = int(data["hop_length"])
        self.n_fft = int(data["filter_length"])
        self.win = int(data["win_length"])
        self.version = config.get("version", "v2")
        self.f0 = int(config.get("f0", 1))
        self.segment_size_frames = int(config["train"]["segment_size"]) // self.hop
        manifest_path = exp_dir / "slices_manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError("Dataset non prétraité (slices_manifest.json absent)")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        feat_dir_name = "3_feature256" if self.version == "v1" else "3_feature768"
        self.items: list[dict[str, Any]] = []
        skipped = 0
        for item in manifest.get("slices", []):
            key = item["key"]
            gt = exp_dir / item["gt"]
            wav16 = exp_dir / item["wav16"]
            feat = exp_dir / feat_dir_name / f"{key}.npy"
            coarse = exp_dir / "2a_f0" / f"{key}.npy"
            fine = exp_dir / "2b-f0nsf" / f"{key}.npy"
            needed = [gt, wav16, feat]
            if self.f0:
                needed += [coarse, fine]
            if not all(p.is_file() for p in needed):
                skipped += 1
                continue
            try:
                frames = int(item.get("frames") or (item.get("samples16k", 0) // 160))
                if frames < self.segment_size_frames + 1:
                    skipped += 1
                    continue
            except Exception:
                skipped += 1
                continue
            self.items.append(
                {
                    "key": key,
                    "gt": gt,
                    "feat": feat,
                    "coarse": coarse,
                    "fine": fine,
                    "speaker_id": int(item.get("speaker_id", 0)),
                    "frames": frames,
                }
            )
        if not self.items:
            raise RuntimeError(
                "Aucun segment exploitable. Vérifiez que le prétraitement, l'extraction F0 et l'extraction HuBERT sont terminés."
            )
        if log and skipped:
            log(f"[Entraînement] {skipped} segment(s) ignoré(s) (fichiers manquants ou trop courts)")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        item = self.items[index]
        wav, sr = sf.read(str(item["gt"]), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != self.sr:
            raise ValueError(f"Sample rate inattendu pour {item['gt']}: {sr} != {self.sr}")
        wav_t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).unsqueeze(0)
        spec = spectrogram_torch(
            wav_t, self.n_fft, self.sr, self.hop, self.win, center=False
        )[0]  # (F, T)
        phone = np.load(item["feat"]).astype(np.float32)
        phone = np.repeat(phone, 2, axis=0)  # 50 Hz -> 100 Hz (matches F0 / spectrogram)
        pitch = np.load(item["coarse"]).astype(np.int64) if self.f0 else np.zeros(phone.shape[0], dtype=np.int64)
        pitchf = np.load(item["fine"]).astype(np.float32) if self.f0 else np.zeros(phone.shape[0], dtype=np.float32)
        n = min(phone.shape[0], spec.shape[-1], len(pitch), len(pitchf), 900)
        if n <= 0:
            raise ValueError(f"Segment vide: {item['key']}")
        spec = spec[:, :n]
        wav_t = wav_t[:, : n * self.hop]
        phone = phone[:n]
        pitch = pitch[:n]
        pitchf = pitchf[:n]
        return {
            "spec": spec,
            "wav": wav_t,
            "phone": torch.from_numpy(np.ascontiguousarray(phone, dtype=np.float32)),
            "pitch": torch.from_numpy(np.ascontiguousarray(pitch, dtype=np.int64)),
            "pitchf": torch.from_numpy(np.ascontiguousarray(pitchf, dtype=np.float32)),
            "sid": torch.tensor(item["speaker_id"], dtype=torch.long),
            "frames": n,
            "key": item["key"],
        }


def collate_training(batch: list[dict[str, Any]]) -> dict[str, Any]:
    max_frames = max(int(x["frames"]) for x in batch)
    B = len(batch)
    F = int(batch[0]["spec"].shape[0])
    D = int(batch[0]["phone"].shape[1])
    hop = int(batch[0]["wav"].shape[1]) // max(1, int(batch[0]["frames"]))
    max_wav = max(int(x["wav"].shape[1]) for x in batch)
    spec = torch.zeros(B, F, max_frames, dtype=torch.float32)
    wav = torch.zeros(B, 1, max_wav, dtype=torch.float32)
    phone = torch.zeros(B, max_frames, D, dtype=torch.float32)
    pitch = torch.zeros(B, max_frames, dtype=torch.int64)
    pitchf = torch.zeros(B, max_frames, dtype=torch.float32)
    lengths = torch.zeros(B, dtype=torch.long)
    wave_lengths = torch.zeros(B, dtype=torch.long)
    sids = torch.zeros(B, dtype=torch.long)
    for i, item in enumerate(batch):
        n = int(item["frames"])
        f = int(item["spec"].shape[1])
        wl = int(item["wav"].shape[1])
        spec[i, :, :n] = item["spec"][:, :n]
        wav[i, :, :wl] = item["wav"]
        phone[i, :n, :] = item["phone"][:n]
        pitch[i, :n] = item["pitch"][:n]
        pitchf[i, :n] = item["pitchf"][:n]
        lengths[i] = min(n, f)
        wave_lengths[i] = wl
        sids[i] = item["sid"]
    return {
        "spec": spec,
        "wav": wav,
        "phone": phone,
        "pitch": pitch,
        "pitchf": pitchf,
        "spec_lengths": lengths,
        "wave_lengths": wave_lengths,
        "sid": sids,
    }


def _emit_logger(exp_dir: Path, log: Logger | None) -> Logger:
    path = exp_dir / "train.log"
    state = {"first": not path.is_file()}

    def emit(message: str) -> None:
        text = f"[{time.strftime('%H:%M:%S')}] {message}"
        try:
            with open(path, "a" if not state["first"] else "a", encoding="utf-8") as handle:
                handle.write(text + "\n")
            state["first"] = False
        except Exception:
            pass
        if log:
            try:
                log(text)
            except Exception:
                pass
        else:
            print(text, flush=True)

    return emit


def _latest_checkpoint(exp_dir: Path, prefix: str) -> tuple[int, Path | None]:
    best_epoch = 0
    best_path: Path | None = None
    for p in exp_dir.glob(f"{prefix}_*.pth"):
        try:
            epoch = int(p.stem.split("_")[-1])
        except ValueError:
            continue
        if epoch > best_epoch:
            best_epoch = epoch
            best_path = p
    return best_epoch, best_path


def _load_pretrained_generator(net_g: torch.nn.Module, path: Path, emit: Logger) -> None:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    current = net_g.state_dict()
    if "emb_g.weight" in state and "emb_g.weight" in current:
        saved_emb = state["emb_g.weight"]
        cur_emb = current["emb_g.weight"]
        if saved_emb.shape != cur_emb.shape and saved_emb.shape[1:] == cur_emb.shape[1:]:
            expanded = cur_emb.clone()
            rows = min(saved_emb.shape[0], cur_emb.shape[0])
            expanded[:rows].copy_(saved_emb[:rows])
            if cur_emb.shape[0] > rows:
                expanded[rows:].copy_(saved_emb[rows - 1 : rows].repeat(cur_emb.shape[0] - rows, 1))
            state["emb_g.weight"] = expanded
    missing, unexpected = net_g.load_state_dict(state, strict=False)
    key_missing = [k for k in missing if not k.startswith("enc_q.")]
    emit(f"[Entraînement] Générateur pré-entraîné chargé: {path.name} (manquants: {len(key_missing)})")


def _load_pretrained_discriminator(net_d: torch.nn.Module, path: Path, emit: Logger) -> None:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    missing, unexpected = net_d.load_state_dict(state, strict=False)
    emit(f"[Entraînement] Discriminateur pré-entraîné chargé: {path.name} (manquants: {len(missing)})")


def _resolve_pretrained(
    meta: dict[str, Any], config: dict[str, Any], emit: Logger, allow_missing: bool
) -> tuple[Path | None, Path | None]:
    version = config.get("version", "v2")
    sr = int(config["sr"])
    f0 = int(config.get("f0", 1))
    g_file, d_file = make_pretrained_filenames(version, sr, f0)
    base_dir = PRETRAINED_V2_DIR if version == "v2" else PRETRAINED_V1_DIR
    g_path = Path(meta.get("train", {}).get("pretrain_g") or base_dir / g_file)
    d_path = Path(meta.get("train", {}).get("pretrain_d") or base_dir / d_file)
    if not meta.get("pretrain", True):
        return None, None
    missing = [str(p) for p in (g_path, d_path) if not p.is_file()]
    if missing:
        msg = (
            "Poids pré-entraînés manquants: "
            + ", ".join(missing)
            + ". Installez les ressources d'entraînement depuis l'onglet Ressources."
        )
        if not allow_missing:
            raise RuntimeError(msg)
        emit("[Avertissement] " + msg + " — entraînement depuis zéro.")
        return None, None
    return g_path, d_path


def train_model(
    exp_id: str,
    *,
    options: dict[str, Any] | None = None,
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> dict[str, Any]:
    """Train an RVC model for an experiment. Supports automatic resume."""
    options = dict(options or {})
    exp_dir = exp_dir_for(exp_id)
    meta = read_experiment(exp_id)
    config = load_config(exp_id)
    emit = _emit_logger(exp_dir, log)
    t_start = time.time()

    epochs = int(options.get("epochs") or meta.get("epochs") or config["train"]["epochs"])
    batch_size = int(options.get("batch_size") or meta.get("batch_size") or config["train"]["batch_size"])
    save_every = max(1, int(options.get("save_every") or meta.get("save_every") or 5))
    epochs = max(1, min(5000, epochs))
    batch_size = max(1, min(64, batch_size))
    allow_missing_pretrained = bool(options.get("allow_missing_pretrained", False))
    resume = bool(options.get("resume", True))
    restart = bool(options.get("restart", False))
    if restart and not resume:
        for prefix in ("G", "D"):
            for p in exp_dir.glob(f"{prefix}_*.pth"):
                try:
                    p.unlink()
                except OSError:
                    pass
    # Keep the experiment settings and config in sync with this run.
    meta["epochs"] = epochs
    meta["batch_size"] = batch_size
    meta["save_every"] = save_every
    update_experiment(exp_id, {"epochs": epochs, "batch_size": batch_size, "save_every": min(epochs, save_every)})
    config = load_config(exp_id)
    config["train"]["epochs"] = epochs
    config["train"]["batch_size"] = batch_size
    config["train"]["log_interval"] = int(options.get("log_interval") or 50)

    speakers = meta.get("speakers") or [{"id": 0, "name": "Voix"}]
    n_spk = len(speakers)
    config["n_spk"] = n_spk
    config["model"]["spk_embed_dim"] = n_spk
    config["speaker_info"] = speakers
    version = config.get("version", "v2")
    sr = int(config["sr"])
    if_f0 = int(config.get("f0", 1))
    data_cfg = config["data"]
    train_cfg = config["train"]
    hop = int(data_cfg["hop_length"])
    segment_frames = int(train_cfg["segment_size"]) // hop
    seg_samples = int(train_cfg["segment_size"])

    device, cuda_half = select_device(options.get("device"))
    training_half = device.type == "cuda" and cuda_half
    emit(
        f"[Entraînement] {exp_id} · {version} · {sr} Hz · F0={'oui' if if_f0 else 'non'} · "
        f"{n_spk} locuteur(s) · {epochs} époque(s) · batch {batch_size} · device {device} · "
        f"{'fp16' if training_half else 'fp32'}"
    )

    dataset = RvcTrainingDataset(exp_dir, config, log=emit)
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        num_workers=0,
        collate_fn=collate_training,
        drop_last=False,
    )
    emit(f"[Entraînement] {len(dataset)} segment(s) chargé(s), {len(loader)} lot(s) par époque")

    # Build networks ---------------------------------------------------------
    config_list = config_to_checkpoint_list(config, n_spk=n_spk)
    # The compact checkpoint list stores the legacy 32 here; the training graph
    # must slice exactly the number of frames used by the losses.
    config_list[1] = segment_frames
    synth_cls = SYNTHESIZER_CLASSES[(version, if_f0)]
    net_g = synth_cls(*config_list, is_half=False).to(device)
    net_d = (MultiPeriodDiscriminatorV2 if version == "v2" else MultiPeriodDiscriminator)(
        config["model"].get("use_spectral_norm", False)
    ).to(device)
    optim_g = torch.optim.AdamW(
        net_g.parameters(), train_cfg["learning_rate"], betas=tuple(train_cfg["betas"]), eps=train_cfg["eps"]
    )
    optim_d = torch.optim.AdamW(
        net_d.parameters(), train_cfg["learning_rate"], betas=tuple(train_cfg["betas"]), eps=train_cfg["eps"]
    )
    grad_scaler = _make_grad_scaler(training_half)

    def save_checkpoint(model: torch.nn.Module, optimizer, epoch: int, path: Path, scheduler=None) -> None:
        payload = {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "iteration": epoch,
            "optimizer": optimizer.state_dict(),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        if scheduler is not None:
            payload["scheduler"] = scheduler.state_dict()
        tmp_path = path.with_suffix(".tmp")
        torch.save(payload, str(tmp_path))
        tmp_path.replace(path)

    # Resume or load pretrained weights -------------------------------------
    start_epoch = 1
    g_epoch, g_ckpt_path = _latest_checkpoint(exp_dir, "G")
    d_epoch, d_ckpt_path = _latest_checkpoint(exp_dir, "D")
    resumed = False
    if resume and g_ckpt_path is not None and d_ckpt_path is not None:
        try:
            ckpt_g = torch.load(str(g_ckpt_path), map_location="cpu", weights_only=False)
            ckpt_d = torch.load(str(d_ckpt_path), map_location="cpu", weights_only=False)
            net_g.load_state_dict(ckpt_g["model"], strict=False)
            net_d.load_state_dict(ckpt_d["model"], strict=False)
            optim_g.load_state_dict(ckpt_g["optimizer"])
            optim_d.load_state_dict(ckpt_d["optimizer"])
            start_epoch = int(ckpt_g.get("iteration", g_epoch)) + 1
            resumed = True
            emit(
                f"[Entraînement] Reprise depuis l'époque {start_epoch - 1} "
                f"({g_ckpt_path.name}, {d_ckpt_path.name})"
            )
        except Exception:
            emit("[Avertissement] Reprise impossible, redémarrage depuis les poids pré-entraînés:\n" + traceback.format_exc())
            start_epoch = 1
            resumed = False

    if not resumed:
        g_pre, d_pre = _resolve_pretrained(meta, config, emit, allow_missing_pretrained)
        if g_pre is not None:
            _load_pretrained_generator(net_g, g_pre, emit)
        if d_pre is not None:
            _load_pretrained_discriminator(net_d, d_pre, emit)

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=train_cfg["lr_decay"])
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=train_cfg["lr_decay"])
    if resumed:
        if "scheduler" in ckpt_g:
            try:
                scheduler_g.load_state_dict(ckpt_g["scheduler"])
            except Exception:
                pass
        if "scheduler" in ckpt_d:
            try:
                scheduler_d.load_state_dict(ckpt_d["scheduler"])
            except Exception:
                pass

    if start_epoch > epochs:
        emit(f"[Entraînement] Le modèle est déjà entraîné jusqu'à l'époque {epochs}. Rien à faire.")
        weights_path = WEIGHTS_DIR / f"{exp_id}.pth"
        if not weights_path.is_file():
            save_training_model(net_g, config, weights_path, info=f"{meta['name']} · {version} · {sr} Hz", speakers=speakers, epoch=g_epoch)
        return {"model_path": str(weights_path), "epoch": g_epoch, "epochs": epochs, "resumed": True, "skipped": True}

    if progress:
        progress(
            max(0.0, min(0.99, (start_epoch - 1) / epochs)),
            f"Entraînement: époque {start_epoch - 1}/{epochs}" + (" (repris)" if resumed else ""),
        )

    metrics_path = exp_dir / "metrics.jsonl"
    global_step = (start_epoch - 1) * max(1, len(loader))
    log_interval = max(1, int(train_cfg.get("log_interval", 50)))
    c_mel = float(train_cfg.get("c_mel", 45.0))
    c_kl = float(train_cfg.get("c_kl", 1.0))
    last_light_epoch = 0
    weights_path = WEIGHTS_DIR / f"{exp_id}.pth"
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    def export_light(epoch: int, force: bool = False) -> None:
        nonlocal last_light_epoch
        last_light_epoch = epoch
        save_training_model(
            net_g,
            config,
            weights_path,
            info=f"{meta['name']} · {version} · {sr} Hz · époque {epoch}",
            speakers=speakers,
            epoch=epoch,
        )

    net_g.train()
    net_d.train()
    stopped = False
    final_epoch = start_epoch - 1
    last_metrics: dict[str, Any] = {}
    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.time()
        step_in_epoch = 0
        for batch_idx, batch in enumerate(loader):
            if should_stop and should_stop():
                stopped = True
                break
            spec = batch["spec"].to(device)
            wav = batch["wav"].to(device)
            phone = batch["phone"].to(device)
            pitch = batch["pitch"].to(device)
            pitchf = batch["pitchf"].to(device)
            spec_lengths = batch["spec_lengths"].to(device)
            wave_lengths = batch["wave_lengths"].to(device)
            sid = batch["sid"].to(device)

            with _amp_autocast(training_half, device.type):
                if if_f0:
                    y_hat, ids_slice, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = net_g(
                        phone, spec_lengths, pitch, pitchf, spec, spec_lengths, sid
                    )
                else:
                    y_hat, ids_slice, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = net_g(
                        phone, spec_lengths, spec, spec_lengths, sid
                    )
                mel = spec_to_mel_torch(
                    spec,
                    int(data_cfg["filter_length"]),
                    int(data_cfg["n_mel_channels"]),
                    sr,
                    data_cfg["mel_fmin"],
                    data_cfg["mel_fmax"],
                )
                y_mel = commons.slice_segments(mel, ids_slice, segment_frames)
                with _amp_autocast(False, device.type):
                    y_hat_mel = mel_spectrogram_torch(
                        y_hat.float().squeeze(1),
                        int(data_cfg["filter_length"]),
                        int(data_cfg["n_mel_channels"]),
                        sr,
                        hop,
                        int(data_cfg["win_length"]),
                        data_cfg["mel_fmin"],
                        data_cfg["mel_fmax"],
                    )
                wave_slice = commons.slice_segments(wav, ids_slice * hop, seg_samples)
                y_d_hat_r, y_d_hat_g, _, _ = net_d(wave_slice, y_hat.detach())
                with _amp_autocast(False, device.type):
                    loss_disc, losses_disc_r, losses_disc_g = discriminator_loss(y_d_hat_r, y_d_hat_g)

            optim_d.zero_grad(set_to_none=True)
            grad_scaler.scale(loss_disc).backward()
            grad_scaler.unscale_(optim_d)
            grad_norm_d = commons.clip_grad_value_(net_d.parameters(), None)
            grad_scaler.step(optim_d)
            grad_scaler.update()

            with _amp_autocast(training_half, device.type):
                y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(wave_slice, y_hat)
                with _amp_autocast(False, device.type):
                    loss_mel_raw = F.l1_loss(y_mel, y_hat_mel)
                    loss_kl_raw = kl_loss(z_p, logs_q, m_p, logs_p, z_mask)
                    loss_fm_raw = feature_loss(fmap_r, fmap_g)
                    loss_gen_raw, losses_gen = generator_loss(y_d_hat_g)
                    loss_mel = loss_mel_raw * c_mel
                    loss_kl = loss_kl_raw * c_kl
                    loss_gen_all = loss_gen_raw + loss_fm_raw + loss_mel + loss_kl

            optim_g.zero_grad(set_to_none=True)
            grad_scaler.scale(loss_gen_all).backward()
            grad_scaler.unscale_(optim_g)
            grad_norm_g = commons.clip_grad_value_(net_g.parameters(), None)
            grad_scaler.step(optim_g)
            grad_scaler.update()

            lr = optim_g.param_groups[0]["lr"]
            last_metrics = {
                "epoch": epoch,
                "step": global_step,
                "loss_disc": round(float(loss_disc.detach().cpu()), 4),
                "loss_gen": round(float(loss_gen_raw.detach().cpu()), 4),
                "loss_fm": round(float(loss_fm_raw.detach().cpu()), 4),
                "loss_mel": round(min(float(loss_mel.detach().cpu()), 500.0), 4),
                "loss_kl": round(min(float(loss_kl.detach().cpu()), 100.0), 4),
                "loss_total": round(float(loss_gen_all.detach().cpu()), 4),
                "grad_norm_d": round(float(grad_norm_d), 4),
                "grad_norm_g": round(float(grad_norm_g), 4),
                "lr": round(float(lr), 8),
                "elapsed": round(time.time() - t_start, 2),
            }
            if global_step % log_interval == 0 or batch_idx == 0:
                emit(
                    f"[Époque {epoch}/{epochs} · lot {batch_idx + 1}/{len(loader)}] "
                    f"disc={last_metrics['loss_disc']:.3f} gen={last_metrics['loss_gen']:.3f} "
                    f"fm={last_metrics['loss_fm']:.3f} mel={last_metrics['loss_mel']:.3f} "
                    f"kl={last_metrics['loss_kl']:.3f} lr={lr:.2e}"
                )
                with open(metrics_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(last_metrics, ensure_ascii=False) + "\n")
            if progress:
                frac = ((epoch - 1) + (batch_idx + 1) / max(1, len(loader))) / epochs
                progress(
                    max(0.0, min(0.999, frac)),
                    f"Époque {epoch}/{epochs} · lot {batch_idx + 1}/{len(loader)} · "
                    f"mel={last_metrics.get('loss_mel', 0):.1f} gen={last_metrics.get('loss_gen', 0):.2f}",
                )
            global_step += 1
            step_in_epoch += 1

        scheduler_g.step()
        scheduler_d.step()
        if stopped:
            # Persist work done before the interruption.
            if step_in_epoch > 0:
                save_checkpoint(net_g, optim_g, epoch, exp_dir / f"G_{epoch}.pth", scheduler_g)
                save_checkpoint(net_d, optim_d, epoch, exp_dir / f"D_{epoch}.pth", scheduler_d)
                export_light(epoch, force=True)
            emit(f"[Entraînement] Arrêt demandé à l'époque {epoch}. Dernier état sauvegardé.")
            raise JobCancelled()

        final_epoch = epoch
        save_now = (epoch % save_every == 0) or (epoch == epochs)
        if save_now:
            save_checkpoint(net_g, optim_g, epoch, exp_dir / f"G_{epoch}.pth", scheduler_g)
            save_checkpoint(net_d, optim_d, epoch, exp_dir / f"D_{epoch}.pth", scheduler_d)
            export_light(epoch)
            # Keep only the two latest heavy checkpoints to limit disk usage.
            for prefix in ("G", "D"):
                ckpts = sorted(
                    exp_dir.glob(f"{prefix}_*.pth"),
                    key=lambda p: int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else 0,
                )
                for old in ckpts[:-2]:
                    try:
                        old.unlink()
                    except OSError:
                        pass
            emit(
                f"[Époque {epoch}/{epochs}] Terminée en {time.time() - epoch_start:.1f}s · "
                f"modèle léger: {weights_path.name}"
            )
        if progress:
            progress(min(0.999, epoch / epochs), f"Époque {epoch}/{epochs} terminée")

    # Training finished normally: always export the final lightweight model.
    if final_epoch >= start_epoch and last_light_epoch != final_epoch:
        save_checkpoint(net_g, optim_g, final_epoch, exp_dir / f"G_{final_epoch}.pth", scheduler_g)
        save_checkpoint(net_d, optim_d, final_epoch, exp_dir / f"D_{final_epoch}.pth", scheduler_d)
        export_light(final_epoch)
    emit(f"[Entraînement] Terminé en {time.time() - t_start:.1f}s. Modèle: {weights_path}")
    if progress:
        progress(1.0, f"Entraînement terminé ({final_epoch}/{epochs} époques)")
    return {
        "model_path": str(weights_path),
        "epoch": final_epoch,
        "epochs": epochs,
        "resumed": resumed,
        "last_metrics": last_metrics,
    }
