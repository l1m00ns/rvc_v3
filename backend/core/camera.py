"""Camera Studio: real-time face swap from a single photo, using ONNX models.

Pipeline (no insightface package needed):
  1. SCRFD 10G (`det_10g.onnx`) detects faces + 5 keypoints.
  2. ArcFace R50 (`w600k_r50.onnx`) extracts a 512-d identity embedding from the
     source photo.
  3. InSwapper 128 (`inswapper_128.onnx`) swaps the face on each camera frame,
     warped back with a feathered mask.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import ASSETS_DIR, OUTPUTS_DIR, ensure_dirs
from backend.core.assets import CAMERA_DIR, camera_models_status, ensure_camera_models

TARGETS_DIR = OUTPUTS_DIR / "camera" / "targets"

ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

_PROCESSOR_CACHE: dict[str, "CameraProcessor"] = {}
_PROCESSOR_LOCK = threading.Lock()


def _cv2():
    try:
        import cv2  # type: ignore

        return cv2
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "OpenCV (cv2) est requis pour la Caméra. Installez les dépendances de la fonctionnalité Caméra."
        ) from exc


def models_ready() -> bool:
    return all(m["installed"] for m in camera_models_status())


def status() -> dict[str, Any]:
    deps_ok = True
    missing: list[str] = []
    for mod in ("cv2", "onnxruntime", "PIL", "numpy"):
        try:
            __import__(mod)
        except Exception:
            deps_ok = False
            missing.append(mod)
    models = camera_models_status()
    ready = deps_ok and all(m["installed"] for m in models)
    return {
        "ready": ready,
        "deps_ok": deps_ok,
        "missing_deps": missing,
        "models": models,
        "models_ready": all(m["installed"] for m in models),
        "targets": list_targets(),
        "features": ["face_swap", "single_image", "live_camera", "download_targets"],
    }


# ------------------------------------------------------------------ geometry
def _similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (Umeyama) mapping src → dst keypoints."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    num = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_d = src - src_mean
    dst_d = dst - dst_mean
    cov = dst_d.T @ src_d / num
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(u @ vt) < 0:
        d[1] = -1.0
    rot = u @ np.diag(d) @ vt
    var_src = float(np.sum(src_d**2) / num)
    if var_src < 1e-9:
        scale = 1.0
    else:
        scale = float(np.sum(s * d) / var_src)
    m = np.zeros((2, 3), dtype=np.float64)
    m[:, :2] = scale * rot
    m[:, 2] = dst_mean - scale * (rot @ src_mean)
    return m.astype(np.float32)


def _nms(boxes: np.ndarray, scores: np.ndarray, thresh: float = 0.4) -> list[int]:
    if boxes.size == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1) * np.maximum(0.0, y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= thresh]
    return keep


class CameraProcessor:
    """Holds the three ONNX sessions and runs detection / embedding / swap."""

    def __init__(self, providers: list[str] | None = None):
        try:
            import onnxruntime as ort  # type: ignore
        except Exception as exc:
            raise RuntimeError("onnxruntime est requis pour la Caméra") from exc
        if not models_ready():
            raise RuntimeError("Les modèles Caméra ne sont pas installés (environ 840 Mo). Lancez leur installation.")
        self.cv2 = _cv2()
        if providers is None:
            providers = ["CPUExecutionProvider"]
            try:
                avail = ort.get_available_providers()
                if "CUDAExecutionProvider" in avail:
                    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            except Exception:
                pass
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.det = ort.InferenceSession(str(CAMERA_DIR / "det_10g.onnx"), sess_options=opts, providers=providers)
        self.arc = ort.InferenceSession(str(CAMERA_DIR / "w600k_r50.onnx"), sess_options=opts, providers=providers)
        self.swap = ort.InferenceSession(str(CAMERA_DIR / "inswapper_128.onnx"), sess_options=opts, providers=providers)
        self.det_input = self.det.get_inputs()[0].name
        self.arc_input = self.arc.get_inputs()[0].name
        self.swap_inputs = [i.name for i in self.swap.get_inputs()]
        self.swap_target_name = next((n for n in self.swap_inputs if "target" in n.lower()), self.swap_inputs[0])
        self.swap_source_name = next((n for n in self.swap_inputs if "source" in n.lower()), self.swap_inputs[1])
        self.emap = self._load_emap()
        self.lock = threading.RLock()

    @staticmethod
    def _load_emap() -> np.ndarray:
        """Load the 512×512 projection matrix stored inside inswapper_128.onnx.

        InSwapper needs ``normalize(normalize(arcface_embedding) @ emap)``; without
        it the output is a broken/black face. Extracted once and cached as emap.npy.
        """
        cache = CAMERA_DIR / "emap.npy"
        if cache.is_file():
            try:
                emap = np.load(str(cache)).astype(np.float32)
                if emap.shape == (512, 512):
                    return emap
            except Exception:
                pass
        try:
            import onnx
            from onnx import numpy_helper

            model = onnx.load(str(CAMERA_DIR / "inswapper_128.onnx"))
            emap = None
            for init in reversed(list(model.graph.initializer)):
                dims = list(init.dims)
                if dims == [512, 512]:
                    emap = numpy_helper.to_array(init).astype(np.float32)
                    break
            if emap is None:
                raise RuntimeError("Matrice emap introuvable dans inswapper_128.onnx")
            np.save(str(cache), emap)
            return emap
        except Exception as exc:
            raise RuntimeError(f"Impossible de charger la matrice emap d'InSwapper : {exc}") from exc

    # ------------------------------------------------------------ detection
    def detect(self, img: np.ndarray, input_size: int = 640, threshold: float = 0.5) -> list[dict[str, Any]]:
        cv2 = self.cv2
        h, w = img.shape[:2]
        im_ratio = float(h) / float(w)
        if im_ratio > 1.0:
            new_h = input_size
            new_w = int(new_h / im_ratio)
        else:
            new_w = input_size
            new_h = int(new_w * im_ratio)
        new_w = max(8, new_w - (new_w % 8))
        new_h = max(8, new_h - (new_h % 8))
        det_scale = float(new_h) / float(h)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((input_size, input_size, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = resized
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, (input_size, input_size), (127.5, 127.5, 127.5), swapRB=True)
        with self.lock:
            outputs = self.det.run(None, {self.det_input: blob})
        outs = [np.asarray(o) for o in outputs]
        scores_out = sorted([o for o in outs if o.shape[-1] == 1], key=lambda o: o.reshape(-1).size, reverse=True)
        bbox_out = sorted([o for o in outs if o.shape[-1] == 4], key=lambda o: o.shape[1], reverse=True)
        kps_out = sorted([o for o in outs if o.shape[-1] == 10], key=lambda o: o.shape[1], reverse=True)
        strides = (8, 16, 32)
        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        all_kps: list[np.ndarray] = []
        feat_w = input_size // 8
        feat_h = input_size // 8
        for idx, stride in enumerate(strides):
            if idx >= len(scores_out) or idx >= len(bbox_out) or idx >= len(kps_out):
                break
            scores = scores_out[idx].reshape(-1)
            bbox_preds = bbox_out[idx].reshape(-1, 4) * stride
            kps_preds = kps_out[idx].reshape(-1, 10) * stride
            fw = input_size // stride
            fh = input_size // stride
            ax = np.arange(fw, dtype=np.float32) * stride
            ay = np.arange(fh, dtype=np.float32) * stride
            gx, gy = np.meshgrid(ax, ay)
            centers = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)
            centers = np.repeat(centers, 2, axis=0)
            n = min(scores.size, bbox_preds.shape[0], kps_preds.shape[0], centers.shape[0])
            scores = scores[:n]
            pos = np.where(scores >= threshold)[0]
            if pos.size == 0:
                continue
            c = centers[pos]
            bp = bbox_preds[pos]
            kp = kps_preds[pos].reshape(-1, 5, 2) + c[:, None, :]
            boxes = np.stack(
                [c[:, 0] - bp[:, 0], c[:, 1] - bp[:, 1], c[:, 0] + bp[:, 2], c[:, 1] + bp[:, 3]],
                axis=-1,
            )
            all_boxes.append(boxes.astype(np.float32))
            all_scores.append(scores[pos].astype(np.float32))
            all_kps.append(kp.astype(np.float32))
        if not all_boxes:
            return []
        boxes = np.concatenate(all_boxes, axis=0) / det_scale
        scores = np.concatenate(all_scores, axis=0)
        kps = np.concatenate(all_kps, axis=0) / det_scale
        keep = _nms(boxes, scores, 0.4)
        faces: list[dict[str, Any]] = []
        for i in keep[:20]:
            box = boxes[i]
            box = np.array(
                [max(0.0, box[0]), max(0.0, box[1]), min(float(w - 1), box[2]), min(float(h - 1), box[3])],
                dtype=np.float32,
            )
            if box[2] - box[0] < 10 or box[3] - box[1] < 10:
                continue
            faces.append({"box": box, "kps": kps[i], "score": float(scores[i])})
        faces.sort(key=lambda f: float((f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1])), reverse=True)
        return faces

    # -------------------------------------------------------------- embedding
    def _align(self, img: np.ndarray, kps: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
        cv2 = self.cv2
        dst = ARCFACE_DST * (float(size) / 112.0)
        m = _similarity_transform(kps, dst)
        crop = cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return crop, m

    def embed(self, img: np.ndarray, faces: list[dict[str, Any]]) -> np.ndarray:
        cv2 = self.cv2
        face = faces[0]
        crop, _ = self._align(img, face["kps"], 112)
        blob = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        with self.lock:
            out = self.arc.run(None, {self.arc_input: blob})[0]
        emb = np.asarray(out, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(emb))
        if norm < 1e-9:
            raise RuntimeError("Empreinte faciale invalide")
        return (emb / norm).astype(np.float32)

    # ------------------------------------------------------------------- swap
    def swap_face(self, frame: np.ndarray, face: dict[str, Any], embedding: np.ndarray, blend: float = 1.0) -> np.ndarray:
        cv2 = self.cv2
        crop128, m = self._align(frame, face["kps"], 128)
        # InSwapper target: aligned RGB crop, pixel range [0, 1] (no centering).
        rgb = crop128[:, :, ::-1].astype(np.float32) / 255.0
        target = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        # InSwapper source: ArcFace embedding projected through the emap matrix, L2-normalised.
        emb = np.asarray(embedding, dtype=np.float32).reshape(1, 512)
        emb = emb / max(1e-9, float(np.linalg.norm(emb)))
        latent = emb @ self.emap
        latent = (latent / max(1e-9, float(np.linalg.norm(latent)))).astype(np.float32)
        source = np.ascontiguousarray(latent, dtype=np.float32)
        with self.lock:
            pred = self.swap.run(
                None,
                {
                    self.swap_target_name: np.ascontiguousarray(target),
                    self.swap_source_name: np.ascontiguousarray(source),
                },
            )[0]
        pred = np.asarray(pred, dtype=np.float32).reshape(pred.shape[-3:])
        # InSwapper outputs RGB in [0, 1].
        face_rgb = np.clip(pred.transpose(1, 2, 0), 0.0, 1.0)
        face_bgr = (face_rgb[:, :, ::-1] * 255.0).astype(np.uint8)
        mask = np.zeros((128, 128), dtype=np.float32)
        cv2.ellipse(mask, (64, 65), (57, 61), 0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), 8.0)
        mask *= float(max(0.0, min(1.0, blend)))
        h, w = frame.shape[:2]
        # ``m`` maps frame coordinates → aligned 128×128 coordinates, so the inverse
        # transform pastes the swapped face back onto the original frame.
        inv_m = cv2.invertAffineTransform(m)
        warped = cv2.warpAffine(face_bgr, inv_m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        alpha = cv2.warpAffine(mask, inv_m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        alpha = alpha[..., None]
        out = frame.astype(np.float32) * (1.0 - alpha) + warped.astype(np.float32) * alpha
        return np.clip(out, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------- live frame
    def process_frame(self, frame_bgr: np.ndarray, embedding: np.ndarray, blend: float = 1.0) -> tuple[np.ndarray, int, float]:
        t0 = time.perf_counter()
        # 480 px is ~1.7× faster than 640 px on CPU and still detects faces reliably.
        faces = self.detect(frame_bgr, input_size=480)
        if not faces:
            return frame_bgr, 0, (time.perf_counter() - t0) * 1000.0
        out = self.swap_face(frame_bgr, faces[0], embedding, blend=blend)
        return out, len(faces), (time.perf_counter() - t0) * 1000.0

    def analyze_target(self, img: np.ndarray) -> dict[str, Any]:
        faces = self.detect(img)
        if not faces:
            raise ValueError("Aucun visage détecté dans la photo. Utilisez une photo nette, de face, avec un seul visage bien éclairé.")
        embedding = self.embed(img, faces)
        box = faces[0]["box"]
        return {
            "embedding": embedding,
            "face_count": len(faces),
            "box": [float(v) for v in box],
            "score": float(faces[0]["score"]),
        }


def get_processor() -> CameraProcessor:
    with _PROCESSOR_LOCK:
        proc = _PROCESSOR_CACHE.get("default")
        if proc is None:
            proc = CameraProcessor()
            _PROCESSOR_CACHE["default"] = proc
        return proc


def clear_processor_cache() -> None:
    with _PROCESSOR_LOCK:
        _PROCESSOR_CACHE.clear()


def install_models(*, log=None, progress=None, should_stop=None) -> dict[str, Any]:
    installed = ensure_camera_models(log=log, progress=progress, should_stop=should_stop)
    clear_processor_cache()
    return {"installed": len(installed), "files": installed}


# ------------------------------------------------------------------- targets
def _target_paths(target_id: str) -> dict[str, Path]:
    safe = "".join(ch for ch in target_id if ch.isalnum() or ch in "_-")
    return {
        "image": TARGETS_DIR / f"{safe}.jpg",
        "thumb": TARGETS_DIR / f"{safe}_thumb.jpg",
        "embedding": TARGETS_DIR / f"{safe}.npy",
        "meta": TARGETS_DIR / f"{safe}.json",
    }


def _public_target(meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": meta["id"],
        "name": meta.get("name") or "Visage",
        "created_at": meta.get("created_at"),
        "face_count": meta.get("face_count", 1),
        "size": meta.get("size"),
        "image_url": f"/files/camera/targets/{meta['id']}.jpg",
        "thumb_url": f"/files/camera/targets/{meta['id']}_thumb.jpg",
    }


def list_targets() -> list[dict[str, Any]]:
    ensure_dirs()
    if not TARGETS_DIR.is_dir():
        return []
    out = []
    for meta_file in sorted(TARGETS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            out.append(_public_target(meta))
        except Exception:
            continue
    return out


def create_target(image_bytes: bytes, name: str = "") -> dict[str, Any]:
    if not image_bytes:
        raise ValueError("Image vide")
    cv2 = _cv2()
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Image illisible (formats acceptés : JPG, PNG, WEBP)")
    if max(img.shape[:2]) > 2048:
        scale = 2048.0 / max(img.shape[:2])
        img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    proc = get_processor()
    info = proc.analyze_target(img)
    TARGETS_DIR.mkdir(parents=True, exist_ok=True)
    tid = uuid.uuid4().hex[:10]
    paths = _target_paths(tid)
    cv2.imwrite(str(paths["image"]), img, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    thumb = img.copy()
    if max(thumb.shape[:2]) > 420:
        s = 420.0 / max(thumb.shape[:2])
        thumb = cv2.resize(thumb, (int(thumb.shape[1] * s), int(thumb.shape[0] * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(paths["thumb"]), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    np.save(str(paths["embedding"]), info["embedding"])
    meta = {
        "id": tid,
        "name": (name or "Visage").strip()[:40],
        "created_at": time.time(),
        "face_count": info["face_count"],
        "score": round(info["score"], 3),
        "box": info["box"],
        "size": [int(img.shape[1]), int(img.shape[0])],
    }
    paths["meta"].write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return _public_target(meta)


def load_target_embedding(target_id: str) -> tuple[dict[str, Any], np.ndarray]:
    paths = _target_paths(target_id)
    if not paths["meta"].is_file() or not paths["embedding"].is_file():
        raise FileNotFoundError("Photo source introuvable")
    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    emb = np.load(str(paths["embedding"])).astype(np.float32).reshape(-1)
    return meta, emb


def delete_target(target_id: str) -> dict[str, Any]:
    paths = _target_paths(target_id)
    if not paths["meta"].is_file():
        raise FileNotFoundError("Photo source introuvable")
    for p in paths.values():
        p.unlink(missing_ok=True)
    return {"deleted": target_id}
