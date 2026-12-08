"""Optional InsightFace buffalo_l encoder for production recognition.

Detection/tracking stay on YOLO. This module only embeds already-cropped faces.
Enabled with REACHY_MINI_FACE_BACKEND=insightface.

Embeddings are a different space from DeepFace ArcFace — store under model tag
``insightface-buffalo_l`` and re-enroll guests (or import experiment templates).
"""

from __future__ import annotations
import sys
import logging
import threading
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray


logger = logging.getLogger(__name__)

INSIGHTFACE_MODEL_TAG = "insightface-buffalo_l"
_PACK = "buffalo_l"

_lock = threading.Lock()
_app: Any = None
_provider: str = "uninitialized"


def provider_name() -> str:
    """Return the ONNX execution provider in use, or "uninitialized" before the model loads."""
    return _provider


def _ensure_app() -> Any:
    global _app, _provider
    with _lock:
        if _app is not None:
            return _app
        from insightface.app import FaceAnalysis

        # CoreML model initialization can hang on macOS with the pinned runtime.
        use_cpu = sys.platform == "darwin"
        app = FaceAnalysis(
            name=_PACK,
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"] if use_cpu else None,
        )
        app.prepare(ctx_id=-1 if use_cpu else 0, det_size=(640, 640))
        _app = app
        try:
            import onnxruntime as ort

            available = ["CPUExecutionProvider"] if use_cpu else ort.get_available_providers()
            for preferred in (
                "CoreMLExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ):
                if preferred in available:
                    _provider = preferred
                    break
            else:
                _provider = str(available)
        except Exception:
            _provider = "unknown"
        logger.info("InsightFace FaceAnalysis ready (%s) provider=%s", _PACK, _provider)
        return _app


def warm_insightface() -> None:
    """Load models once; safe to call from a background thread."""
    app = _ensure_app()
    dummy = np.zeros((160, 160, 3), dtype=np.uint8)
    _ = app.get(dummy)


def _best_face(faces: list[Any]) -> Any:
    return max(faces, key=lambda f: float(getattr(f, "det_score", 0.0) or 0.0))


def _embedding_from_face(face: Any) -> NDArray[np.float32]:
    emb = getattr(face, "normed_embedding", None)
    if emb is None:
        emb = getattr(face, "embedding", None)
    if emb is None:
        raise ValueError("InsightFace returned no embedding")
    vec = np.asarray(emb, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if vec.size == 0 or not np.isfinite(norm) or norm <= 0:
        raise ValueError("InsightFace returned an invalid embedding")
    return (vec / norm).astype(np.float32, copy=False)


def _kps_to_list(face: Any, *, offset_x: float = 0.0, offset_y: float = 0.0) -> list[list[float]] | None:
    """5-point landmarks (eyes, nose, mouth) in full-frame pixel coords."""
    kps = getattr(face, "kps", None)
    if kps is None:
        return None
    pts = np.asarray(kps, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return None
    out: list[list[float]] = []
    for x, y in pts:
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        out.append([float(x + offset_x), float(y + offset_y)])
    return out or None


def encode_face_crop(image: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Return one L2-normalized InsightFace embedding for a BGR/RGB face crop.

    Crops from YOLO are often tight; pad and run detector+recognition on the
    padded crop. Falls back to a full get() on the pad when needed.
    """
    if image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("A color face image is required")
    app = _ensure_app()
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    # Pad so SCRFD still sees context (tight YOLO crops often fail bare).
    h, w = arr.shape[:2]
    pad = max(16, int(0.35 * max(h, w)))
    padded = cv2.copyMakeBorder(arr, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    with _lock:
        faces = app.get(padded)
    if not faces:
        # Last resort: try the raw crop.
        with _lock:
            faces = app.get(arr)
    if not faces:
        raise ValueError("InsightFace found no face in the crop")
    return _embedding_from_face(_best_face(faces))


def landmarks_for_box(
    frame: NDArray[np.uint8],
    box: tuple[int, int, int, int],
) -> list[list[float]] | None:
    """InsightFace 5-point landmarks for a YOLO box, in full-frame coordinates.

    Same dots the experiment tester drew (eyes / nose / mouth corners).
    """
    image = np.asarray(frame)
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        return None
    height, width = image.shape[:2]
    x, y, box_w, box_h = (int(v) for v in box)
    if box_w < 8 or box_h < 8:
        return None
    pad_x = max(8, int(0.25 * box_w))
    pad_y = max(8, int(0.25 * box_h))
    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(width, x + box_w + pad_x)
    bottom = min(height, y + box_h + pad_y)
    if right - left < 16 or bottom - top < 16:
        return None
    roi = np.ascontiguousarray(image[top:bottom, left:right])
    app = _ensure_app()
    with _lock:
        faces = app.get(roi)
    if not faces:
        return None
    return _kps_to_list(_best_face(faces), offset_x=float(left), offset_y=float(top))
