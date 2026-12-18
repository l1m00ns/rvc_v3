"""Architecture and training configuration templates for RVC v1 and v2."""

from __future__ import annotations

import copy
from typing import Any

SUPPORTED_SAMPLE_RATES = (32000, 40000, 48000)


def _base_model() -> dict[str, Any]:
    return {
        "inter_channels": 192,
        "hidden_channels": 192,
        "filter_channels": 768,
        "n_heads": 2,
        "n_layers": 6,
        "kernel_size": 3,
        "p_dropout": 0,
        "resblock": "1",
        "resblock_kernel_sizes": [3, 7, 11],
        "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        "upsample_initial_channel": 512,
        "use_spectral_norm": False,
        "gin_channels": 256,
        "spk_embed_dim": 1,
    }


def _rates(version: str, sr: int) -> tuple[list[int], list[int], int]:
    """Return (upsample_rates, upsample_kernel_sizes, hop_length)."""
    if version == "v1":
        table = {
            32000: ([10, 4, 2, 2, 2], [16, 16, 4, 4, 4], 320),
            40000: ([10, 10, 2, 2], [16, 16, 4, 4], 400),
            48000: ([10, 6, 2, 2, 2], [16, 16, 4, 4, 4], 480),
        }
    elif version == "v2":
        table = {
            32000: ([10, 8, 2, 2], [20, 16, 4, 4], 320),
            40000: ([10, 10, 2, 2], [16, 16, 4, 4], 400),
            48000: ([12, 10, 2, 2], [24, 20, 4, 4], 480),
        }
    else:
        raise ValueError(f"Version inconnue: {version}")
    if sr not in table:
        raise ValueError(f"Taux d'échantillonnage non pris en charge pour {version}: {sr}")
    return table[sr]


def get_config_template(version: str, sr: int, f0: int = 1, n_spk: int = 1) -> dict[str, Any]:
    """Return a full config dict (model + data + train) for an experiment."""
    upsample_rates, upsample_kernel_sizes, hop_length = _rates(version, sr)
    # Segment lengths follow the upstream per-version/sample-rate configs.
    if version == "v1":
        segment_frames = {32000: 40, 40000: 32, 48000: 24}[int(sr)]
    else:
        segment_frames = {32000: 40, 40000: 36, 48000: 36}[int(sr)]
    model = _base_model()
    model.update(
        {
            "upsample_rates": upsample_rates,
            "upsample_kernel_sizes": upsample_kernel_sizes,
            "spk_embed_dim": int(n_spk),
        }
    )
    return {
        "train": {
            "log_interval": 50,
            "seed": 1234,
            "epochs": 200 if version == "v1" else 100,
            "learning_rate": 1e-4,
            "betas": [0.8, 0.99],
            "eps": 1e-9,
            "batch_size": 4,
            "lr_decay": 0.999875,
            "segment_size": int(segment_frames * hop_length),
            "init_lr_ratio": 1,
            "warmup_epochs": 0,
            "c_mel": 45,
            "c_kl": 1.0,
        },
        "data": {
            "max_wav_value": 32768.0,
            "sampling_rate": int(sr),
            "filter_length": 2048,
            "hop_length": int(hop_length),
            "win_length": 2048,
            "n_mel_channels": 128,
            "mel_fmin": 0.0,
            "mel_fmax": None,
        },
        "model": model,
        "f0": int(bool(f0)),
        "version": version,
        "sr": int(sr),
        "n_spk": int(n_spk),
    }


def config_to_checkpoint_list(config: dict[str, Any], n_spk: int | None = None) -> list[Any]:
    """Convert a config dict to the compact list stored in exported .pth files."""
    m = config["model"]
    d = config["data"]
    spk = int(n_spk if n_spk is not None else config.get("n_spk", m.get("spk_embed_dim", 1)))
    return [
        int(d["filter_length"]) // 2 + 1,
        32,
        int(m["inter_channels"]),
        int(m["hidden_channels"]),
        int(m["filter_channels"]),
        int(m["n_heads"]),
        int(m["n_layers"]),
        int(m["kernel_size"]),
        m["p_dropout"],
        m["resblock"],
        list(m["resblock_kernel_sizes"]),
        [list(x) for x in m["resblock_dilation_sizes"]],
        list(m["upsample_rates"]),
        int(m["upsample_initial_channel"]),
        list(m["upsample_kernel_sizes"]),
        spk,
        int(m["gin_channels"]),
        int(d["sampling_rate"]),
    ]


def checkpoint_list_to_config(config_list: list[Any]) -> dict[str, Any]:
    """Build a config dict from the compact checkpoint list (for extraction)."""
    sr = int(config_list[17])
    upsample_rates = list(config_list[12])
    # Infer hop length from upsample product (rates multiply to the sample rate / 100Hz hop).
    hop = int(round(sr / max(1, _product(upsample_rates))))
    if hop not in (320, 400, 480):
        hop = int(sr // 100)
    config = {
        "data": {
            "max_wav_value": 32768.0,
            "sampling_rate": sr,
            "filter_length": (int(config_list[0]) - 1) * 2,
            "hop_length": hop,
            "win_length": 2048,
            "n_mel_channels": 128,
            "mel_fmin": 0.0,
            "mel_fmax": None,
        },
        "model": {
            "inter_channels": int(config_list[2]),
            "hidden_channels": int(config_list[3]),
            "filter_channels": int(config_list[4]),
            "n_heads": int(config_list[5]),
            "n_layers": int(config_list[6]),
            "kernel_size": int(config_list[7]),
            "p_dropout": config_list[8],
            "resblock": config_list[9],
            "resblock_kernel_sizes": list(config_list[10]),
            "resblock_dilation_sizes": [list(x) for x in config_list[11]],
            "upsample_rates": upsample_rates,
            "upsample_initial_channel": int(config_list[13]),
            "upsample_kernel_sizes": list(config_list[14]),
            "spk_embed_dim": int(config_list[15]),
            "gin_channels": int(config_list[16]),
            "use_spectral_norm": False,
        },
        "sr": sr,
        "n_spk": int(config_list[15]),
    }
    return config


def _product(values) -> int:
    out = 1
    for value in values:
        out *= int(value)
    return out


def make_pretrained_filenames(version: str, sr: int, f0: int) -> tuple[str, str]:
    """Return (generator_file, discriminator_file) names for pretrained weights."""
    srk = f"{int(sr) // 1000}k"
    prefix = "f0" if f0 else ""
    return f"{prefix}G{srk}.pth", f"{prefix}D{srk}.pth"


def deep_copy_config(config: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(config)
