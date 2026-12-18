"""WebSocket real-time voice conversion endpoint (/ws/realtime)."""

from __future__ import annotations

import asyncio
import json
import time
import traceback
from typing import Any

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.core.models import resolve_model_path
from backend.rvc.realtime import INPUT_SR, RealtimeConfig, RealtimeSession

router = APIRouter()


def _resolve_config(raw: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(raw or {})
    model_id = cfg.pop("model_id", None)
    if model_id and not cfg.get("model_path"):
        cfg["model_path"] = str(resolve_model_path(str(model_id)))
    if cfg.get("model_path"):
        from pathlib import Path

        p = Path(str(cfg["model_path"]))
        if not p.is_file():
            # Accept a bare model filename as well.
            try:
                cfg["model_path"] = str(resolve_model_path(p.name))
            except Exception:
                raise ValueError(f"Modèle introuvable: {cfg['model_path']}")
        else:
            cfg["model_path"] = str(p)
    index_value = cfg.get("index_path")
    if index_value:
        from pathlib import Path

        from backend.config import INDICES_DIR

        ip = Path(str(index_value))
        if not ip.is_file():
            ip = INDICES_DIR / ip.name
        if ip.is_file():
            cfg["index_path"] = str(ip)
        else:
            cfg["index_path"] = None
    else:
        cfg["index_path"] = None
    return cfg


@router.websocket("/ws/realtime")
async def realtime_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    session: RealtimeSession | None = None
    stats_task: asyncio.Task | None = None
    send_lock = asyncio.Lock()

    async def send_json(payload: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_text(json.dumps(payload, ensure_ascii=False))

    async def send_bytes(data: bytes) -> None:
        async with send_lock:
            await websocket.send_bytes(data)

    async def stats_loop() -> None:
        try:
            while True:
                await asyncio.sleep(2.0)
                if session is None:
                    return
                st = await asyncio.to_thread(session.stats)
                await send_json({"type": "stats", **st})
        except asyncio.CancelledError:
            return
        except Exception:
            return

    try:
        await send_json({"type": "hello", "input_sr": INPUT_SR, "message": "RVC Studio temps réel prêt"})
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                raw = message["bytes"]
                if session is None:
                    await send_json({"type": "error", "message": "Session non démarrée : envoyez d'abord {type:'start', config:{...}}"})
                    continue
                if len(raw) % 4 != 0:
                    await send_json({"type": "error", "message": "Trame binaire float32 invalide"})
                    continue
                chunk = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
                try:
                    blocks = await asyncio.to_thread(session.process, chunk)
                except Exception as exc:
                    await send_json({"type": "error", "message": str(exc)})
                    continue
                for block in blocks:
                    await send_bytes(np.ascontiguousarray(block, dtype="<f4").tobytes())
                continue
            text = message.get("text")
            if text is None:
                continue
            try:
                msg = json.loads(text)
            except Exception:
                await send_json({"type": "error", "message": "Message JSON invalide"})
                continue
            mtype = str(msg.get("type") or "")
            try:
                if mtype == "start":
                    if session is not None:
                        if stats_task:
                            stats_task.cancel()
                        session = None
                    cfg_raw = _resolve_config(msg.get("config") or {})
                    cfg = RealtimeConfig(**{k: v for k, v in cfg_raw.items() if k in RealtimeConfig.__annotations__}).normalized()
                    if not cfg.model_path:
                        await send_json({"type": "error", "message": "Aucun modèle sélectionné"})
                        continue
                    session = await asyncio.to_thread(RealtimeSession, cfg, "realtime")
                    # Validate that the model loads before streaming audio.
                    model = await asyncio.to_thread(session.engine.get_model, cfg.model_path)
                    # Preload HuBERT / RMVPE so the first audio block does not pay the cold-start cost.
                    def _preload() -> None:
                        try:
                            from backend.rvc.hubert import get_hubert

                            get_hubert(device=session.engine.device, is_half=session.engine.is_half)
                        except Exception:
                            traceback.print_exc()
                        if cfg.f0_method == "rmvpe":
                            try:
                                from backend.rvc.f0 import get_rmvpe

                                get_rmvpe(device=session.engine.device, is_half=session.engine.is_half)
                            except Exception:
                                traceback.print_exc()

                    await asyncio.to_thread(_preload)
                    if cfg.speaker_id >= model.n_spk:
                        await send_json({"type": "error", "message": f"Locuteur {cfg.speaker_id} invalide (le modèle en compte {model.n_spk})"})
                        session = None
                        continue
                    if stats_task:
                        stats_task.cancel()
                    stats_task = asyncio.create_task(stats_loop())
                    await send_json(
                        {
                            "type": "ready",
                            "input_sr": INPUT_SR,
                            "out_sr": session.out_sr,
                            "block_ms": session.config.block_ms,
                            "block_samples_in": int(round(session.config.block_ms / 1000 * INPUT_SR)),
                            "model": {
                                "path": model.path,
                                "sr": model.sr,
                                "version": model.version,
                                "f0": bool(model.f0),
                                "n_spk": model.n_spk,
                            },
                            "config": session.config.__dict__,
                        }
                    )
                elif mtype == "config":
                    if session is None:
                        await send_json({"type": "error", "message": "Session non démarrée"})
                        continue
                    cfg_updates = msg.get("config") or {}
                    updates = {}
                    for key, value in cfg_updates.items():
                        if key == "model_id":
                            continue
                        if key in RealtimeConfig.__annotations__:
                            updates[key] = value
                    new_cfg = await asyncio.to_thread(session.update_config, updates)
                    if new_cfg.model_path:
                        model = await asyncio.to_thread(session.engine.get_model, new_cfg.model_path)
                        if new_cfg.speaker_id >= model.n_spk:
                            new_cfg = await asyncio.to_thread(session.update_config, {"speaker_id": 0})
                    await send_json({"type": "config", "config": new_cfg.__dict__, "out_sr": session.out_sr})
                elif mtype == "reset":
                    if session is not None:
                        await asyncio.to_thread(session.reset)
                    await send_json({"type": "reset"})
                elif mtype == "stats":
                    if session is None:
                        await send_json({"type": "error", "message": "Session non démarrée"})
                    else:
                        st = await asyncio.to_thread(session.stats)
                        await send_json({"type": "stats", **st})
                elif mtype == "flush":
                    if session is not None:
                        blocks = await asyncio.to_thread(session.flush)
                        for block in blocks:
                            await send_bytes(np.ascontiguousarray(block, dtype="<f4").tobytes())
                    await send_json({"type": "flushed"})
                elif mtype == "stop":
                    if session is not None:
                        blocks = await asyncio.to_thread(session.flush)
                        for block in blocks:
                            await send_bytes(np.ascontiguousarray(block, dtype="<f4").tobytes())
                    if stats_task:
                        stats_task.cancel()
                        stats_task = None
                    session = None
                    await send_json({"type": "stopped"})
                elif mtype == "ping":
                    await send_json({"type": "pong", "ts": time.time()})
                else:
                    await send_json({"type": "error", "message": f"Type de message inconnu: {mtype}"})
            except Exception as exc:
                traceback.print_exc()
                await send_json({"type": "error", "message": str(exc)})
    except WebSocketDisconnect:
        pass
    finally:
        if stats_task:
            stats_task.cancel()
        session = None
