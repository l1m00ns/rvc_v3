"""Streaming RVC conversion session used by the /ws/realtime WebSocket."""

from __future__ import annotations

import threading
import time
import traceback
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from backend.core.audio import resample_audio
from backend.rvc.inference import ConvertParams, RVCInferenceEngine

INPUT_SR = 16000


@dataclass
class RealtimeConfig:
    model_path: str = ""
    index_path: str | None = None
    speaker_id: int = 0
    pitch: int = 0
    f0_method: str = "rmvpe"
    index_rate: float = 0.75
    rms_mix_rate: float = 0.25
    protect: float = 0.33
    formant: float = 0.0
    input_gain: float = 1.0
    output_gain: float = 1.0
    silent_threshold: float = 0.003
    block_ms: int = 400
    crossfade_ms: int = 60
    context_ms: int = 120
    output_sr: int = 48000
    monitor: bool = True

    def normalized(self) -> "RealtimeConfig":
        data = asdict(self)
        data["speaker_id"] = max(0, int(self.speaker_id))
        data["pitch"] = max(-48, min(48, int(self.pitch)))
        data["index_rate"] = max(0.0, min(1.0, float(self.index_rate)))
        data["rms_mix_rate"] = max(0.0, min(1.0, float(self.rms_mix_rate)))
        data["protect"] = max(0.0, min(0.5, float(self.protect)))
        data["formant"] = max(-12.0, min(12.0, float(self.formant)))
        data["input_gain"] = max(0.0, min(8.0, float(self.input_gain)))
        data["output_gain"] = max(0.0, min(8.0, float(self.output_gain)))
        data["silent_threshold"] = max(0.0, min(0.2, float(self.silent_threshold)))
        data["block_ms"] = int(max(120, min(1500, int(self.block_ms))))
        data["crossfade_ms"] = int(max(0, min(300, int(self.crossfade_ms))))
        data["context_ms"] = int(max(0, min(500, int(self.context_ms))))
        data["output_sr"] = int(self.output_sr) if int(self.output_sr) in (16000, 24000, 32000, 44100, 48000) else 48000
        return RealtimeConfig(**data)


class RealtimeSession:
    """Turns a stream of 16 kHz mono float blocks into converted audio blocks."""

    def __init__(self, config: RealtimeConfig, engine_tag: str = "realtime"):
        self.config = config.normalized()
        self.engine = RVCInferenceEngine(engine_tag)
        self.lock = threading.RLock()
        self.in_buffer = np.zeros(0, dtype=np.float32)
        self.prev_context = np.zeros(0, dtype=np.float32)
        self.overlap_tail: np.ndarray | None = None
        self.out_sr = int(self.config.output_sr)
        self.model_sr: int | None = None
        self.frames_in_total = 0
        self.frames_out_total = 0
        self.processing_ms_total = 0.0
        self.blocks_total = 0
        self.started = False

    # -- config -------------------------------------------------------------
    def update_config(self, updates: dict[str, Any]) -> RealtimeConfig:
        with self.lock:
            data = asdict(self.config)
            for key, value in updates.items():
                if key in data and value is not None:
                    data[key] = value
            new_cfg = RealtimeConfig(**data).normalized()
            if new_cfg.output_sr != self.out_sr or new_cfg.block_ms != self.config.block_ms or new_cfg.context_ms != self.config.context_ms:
                new_cfg = self._reset_buffers_for(new_cfg)
            self.config = new_cfg
        return self.config

    def _reset_buffers_for(self, cfg: RealtimeConfig) -> RealtimeConfig:
        self.in_buffer = np.zeros(0, dtype=np.float32)
        self.prev_context = np.zeros(0, dtype=np.float32)
        self.overlap_tail = None
        self.out_sr = int(cfg.output_sr)
        return cfg

    def reset(self) -> None:
        with self.lock:
            self.in_buffer = np.zeros(0, dtype=np.float32)
            self.prev_context = np.zeros(0, dtype=np.float32)
            self.overlap_tail = None
            self.started = False

    # -- helpers ------------------------------------------------------------
    def _samples(self, ms: int, sr: int) -> int:
        return max(1, int(round(sr * ms / 1000.0)))

    def _block_samples(self) -> int:
        return self._samples(self.config.block_ms, INPUT_SR)

    def _convert_params(self) -> ConvertParams:
        cfg = self.config
        return ConvertParams(
            model_path=cfg.model_path,
            index_path=cfg.index_path,
            speaker_id=cfg.speaker_id,
            pitch=cfg.pitch,
            f0_method=cfg.f0_method,
            index_rate=cfg.index_rate,
            rms_mix_rate=cfg.rms_mix_rate,
            protect=cfg.protect,
            resample_sr=0,
            formant=cfg.formant,
            filter_radius=3,
            seed=None,
        )

    def _fade(self, n: int, fade_in: bool) -> np.ndarray:
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        return ramp if fade_in else 1.0 - ramp

    # -- streaming ----------------------------------------------------------
    def process(self, chunk: np.ndarray) -> list[np.ndarray]:
        """Feed a 16 kHz float32 chunk. Returns zero or more converted blocks at ``output_sr``."""
        if not self.config.model_path:
            raise RuntimeError("Aucun modèle sélectionné pour le temps réel")
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return []
        x = x * float(self.config.input_gain)
        outputs: list[np.ndarray] = []
        with self.lock:
            self.in_buffer = np.concatenate([self.in_buffer, x])
            block = self._block_samples()
            while self.in_buffer.size >= block:
                piece = self.in_buffer[:block]
                self.in_buffer = self.in_buffer[block:]
                out = self._process_block(piece)
                if out is not None and out.size:
                    outputs.append(out)
        return outputs

    def flush(self) -> list[np.ndarray]:
        """Finish the pending partial block and overlap tail."""
        with self.lock:
            outputs: list[np.ndarray] = []
            block = self._block_samples()
            if self.in_buffer.size > 0:
                pad = np.zeros(block - self.in_buffer.size, dtype=np.float32)
                piece = np.concatenate([self.in_buffer, pad])
                self.in_buffer = np.zeros(0, dtype=np.float32)
                out = self._process_block(piece)
                if out is not None and out.size:
                    outputs.append(out)
            if self.overlap_tail is not None and self.overlap_tail.size:
                outputs.append(self.overlap_tail.astype(np.float32).copy())
                self.overlap_tail = None
            return outputs

    def _process_block(self, block: np.ndarray) -> np.ndarray | None:
        cfg = self.config
        out_len = int(round(block.size / INPUT_SR * self.out_sr))
        rms = float(np.sqrt(np.mean(np.square(block)))) if block.size else 0.0
        if rms < cfg.silent_threshold:
            self.prev_context = np.zeros(0, dtype=np.float32)
            silent = np.zeros(out_len, dtype=np.float32)
            return self._apply_crossfade(silent)
        t0 = time.perf_counter()
        try:
            context = self._samples(cfg.context_ms, INPUT_SR)
            ctx = self.prev_context if (context > 0 and self.prev_context.size) else np.zeros(0, dtype=np.float32)
            combined = np.concatenate([ctx, block]) if ctx.size else block
            # No extra context padding: the block + previous context already provide margins,
            # and skipping ~2 s of padding per block makes streaming several times faster.
            result = self.engine.convert(combined, self._convert_params(), audio_sr=INPUT_SR, pad_seconds=0.0)
            audio = np.asarray(result["audio"], dtype=np.float32)
            model_sr = int(result["sr"])
            self.model_sr = model_sr
            # Drop the output that corresponds to the inference context.
            ctx_out = int(round(ctx.size / INPUT_SR * model_sr))
            if ctx.size and audio.size > ctx_out:
                audio = audio[ctx_out:]
            if model_sr != self.out_sr:
                audio = resample_audio(audio, model_sr, self.out_sr).astype(np.float32)
            # Normalize length to the expected block duration.
            if audio.size < out_len:
                audio = np.pad(audio, (0, out_len - audio.size))
            elif audio.size > out_len:
                audio = audio[:out_len]
            audio = audio * float(cfg.output_gain)
            audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
            self.prev_context = block[-context:].copy() if context > 0 else np.zeros(0, dtype=np.float32)
            self.frames_in_total += block.size
            self.frames_out_total += audio.size
            self.processing_ms_total += (time.perf_counter() - t0) * 1000.0
            self.blocks_total += 1
            self.started = True
            return self._apply_crossfade(audio)
        except Exception:
            # Never kill the stream because of one isolated inference failure.
            print("[Realtime] Erreur de conversion d'un bloc:\n" + traceback.format_exc(), flush=True)
            self.prev_context = np.zeros(0, dtype=np.float32)
            return np.zeros(out_len, dtype=np.float32)

    def _apply_crossfade(self, audio: np.ndarray) -> np.ndarray:
        fade = self._samples(self.config.crossfade_ms, self.out_sr)
        if fade <= 0 or audio.size <= fade * 2:
            return audio
        y = audio.copy()
        tail = self.overlap_tail
        if tail is not None:
            n = min(fade, tail.size, y.size)
            y[:n] = y[:n] * self._fade(n, True) + tail[-n:] * self._fade(n, False)
        self.overlap_tail = y[-fade:].copy()
        return y[:-fade]

    def stats(self) -> dict[str, Any]:
        audio_in_s = self.frames_in_total / INPUT_SR
        audio_out_s = self.frames_out_total / max(1, self.out_sr)
        return {
            "config": asdict(self.config),
            "out_sr": self.out_sr,
            "model_sr": self.model_sr,
            "input_seconds": round(audio_in_s, 2),
            "output_seconds": round(audio_out_s, 2),
            "processing_ms_total": round(self.processing_ms_total, 1),
            "blocks": self.blocks_total,
            "avg_block_ms": round(self.processing_ms_total / max(1, self.blocks_total), 1) if self.blocks_total else 0.0,
            "realtime_factor": round((self.processing_ms_total / 1000.0) / audio_in_s, 2) if audio_in_s > 0 else 0.0,
        }
