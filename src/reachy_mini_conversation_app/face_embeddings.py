"""Face detection (YOLO) and recognition (InsightFace by default).

Optional DeepFace ArcFace remains available via REACHY_MINI_FACE_BACKEND=deepface
for gallery rollback only — production uses InsightFace buffalo_l.
"""

from __future__ import annotations
import os
import atexit
import logging
import threading
from typing import Any, cast
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor


# Cap BLAS / TF threads before DeepFace imports TensorFlow. Unbounded threads
# hold the GIL long enough that WebRTC get_frame() and YOLO drop to ~0 Hz.
for _thread_env, _thread_default in (
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("TF_NUM_INTRAOP_THREADS", "1"),
    ("TF_NUM_INTEROP_THREADS", "1"),
):
    os.environ.setdefault(_thread_env, _thread_default)

import cv2  # noqa: E402  # needs thread env vars set first
import numpy as np  # noqa: E402  # needs thread env vars set first
from numpy.typing import NDArray  # noqa: E402  # needs thread env vars set first

from reachy_mini_conversation_app import face_yolo  # noqa: E402  # needs thread env vars set first


logger = logging.getLogger(__name__)
_detector_error: str | None = None
_tf_threads_configured = False
_arcface_pool: ProcessPoolExecutor | None = None
_arcface_pool_lock = threading.Lock()


def _configure_tf_threads() -> None:
    """Keep ArcFace from saturating every core during warm / encode."""
    global _tf_threads_configured
    if _tf_threads_configured:
        return
    _tf_threads_configured = True
    try:
        import tensorflow as tf

        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except Exception:
        pass
    try:
        cv2.setNumThreads(2)
    except Exception:
        pass


LEGACY_FACE_MODEL = "sface-2021dec"


def face_backend() -> str:
    """Recognition backend: ``insightface`` (default) or ``deepface`` (optional rollback)."""
    raw = os.environ.get("REACHY_MINI_FACE_BACKEND", "insightface").strip().lower()
    if raw in {"deepface", "arcface", "tf", "tensorflow"}:
        return "deepface"
    return "insightface"


def _active_face_model() -> str:
    if face_backend() == "insightface":
        from reachy_mini_conversation_app.insightface_encoder import INSIGHTFACE_MODEL_TAG

        return INSIGHTFACE_MODEL_TAG
    return "ArcFace"


# Model tag stored in SQLite face_vectors.model (must match the encoder space).
FACE_MODEL = _active_face_model()


# Live name / re-ID match on L2-normalized ArcFace vectors (cosine similarity).
# DeepFace's published ArcFace cosine-distance threshold is 0.68 → similarity 0.32.
# Default 0.55 is the candidate floor (was 0.45 — too permissive; impostors could match).
# Strong confirm / learning should sit higher (see FACE_CONFIRM / FACE_REINFORCE). Override with
# REACHY_MINI_FACE_SIMILARITY (0–1).
def _similarity_threshold() -> float:
    raw = os.environ.get("REACHY_MINI_FACE_SIMILARITY", "").strip()
    if not raw:
        return 0.55
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring invalid REACHY_MINI_FACE_SIMILARITY=%r; using 0.55", raw)
        return 0.55
    return min(0.95, max(0.20, value))


FACE_SIMILARITY_THRESHOLD = _similarity_threshold()


# Strong recognition floor for conversational confirmation (never auto-confirm at candidate).
# Override with REACHY_MINI_FACE_STRONG (must be > candidate). Calibrate before claiming accuracy.
def _strong_threshold() -> float:
    raw = os.environ.get("REACHY_MINI_FACE_STRONG", "").strip()
    default = 0.70
    if not raw:
        return max(FACE_SIMILARITY_THRESHOLD, default)
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring invalid REACHY_MINI_FACE_STRONG=%r; using %.2f", raw, default)
        return max(FACE_SIMILARITY_THRESHOLD, default)
    return max(FACE_SIMILARITY_THRESHOLD, min(0.95, value))


FACE_STRONG_THRESHOLD = _strong_threshold()
# Best-vs-second-best margin (was 0.05 — ambiguous pairs still confirmed).
FACE_MATCH_MARGIN = float(os.environ.get("REACHY_MINI_FACE_MARGIN", "0.08") or 0.08)
FACE_RECOGNITION_INTERVAL = 0.4
# Independent agreeing observations before awaiting confirmation (was 2; never auto-confirm).
FACE_MATCH_VOTES = int(os.environ.get("REACHY_MINI_FACE_MATCH_VOTES", "3") or 3)
# Online learning: only stage a candidate when clearly the same person (consent still required).
FACE_REINFORCE_THRESHOLD = max(FACE_STRONG_THRESHOLD, 0.80)
FACE_REINFORCE_INTERVAL = 2.0
FACE_TEMPLATE_LIMIT = 12
# Strip a sticky name after this many *strong* mismatches (not weak same-person views).
FACE_FAIL_VOTES = 4
# Below-threshold but still "most like labeled person" — keep the name (looking down, etc.).
# Was 0.15 — kept wrong names on swapped tracks far too long.
FACE_KEEP_LABEL_FLOOR = float(os.environ.get("REACHY_MINI_FACE_KEEP_FLOOR", "0.40") or 0.40)
_DEFAULT_DETECTOR = "yolo"
_YOLO_DETECTOR = "yolo"
_DEEPFACE_SSD_ROLLBACK = "deepface_ssd"
_LEGACY_SSD_ALIAS = "ssd"
_REFUSED_DETECTORS = {"opencv", "yunet"}
_DEEPFACE_DETECTORS = {
    "ssd",
    "deepface_ssd",
    "retinaface",
    "mtcnn",
    "fastmtcnn",
    "mediapipe",
    "centerface",
    "yolov8n",
    "yolov11n",
}
_ALLOWED_DETECTORS = {_YOLO_DETECTOR, *_DEEPFACE_DETECTORS}


def face_identity_enabled() -> bool:
    """Return whether named face memory / recognition is on (default on).

    Detection and anonymous Person tracking stay active either way. When off,
    introductions are ignored and saved ArcFace profiles are not matched.
    Profiles remain on disk in guest_profiles.sqlite3 for the next time identity is on.
    """
    raw = os.environ.get("REACHY_MINI_FACE_IDENTITY", "1").strip().lower()
    if raw in {"0", "false", "no", "off", "disable", "disabled"}:
        return False
    return True


def face_reinforce_enabled() -> bool:
    """Return whether automatic face-template reinforcement is on (default off).

    Explicit enrollment and recognition stay available either way. When off,
    live high-similarity crops are not appended as new templates. Opt in with
    REACHY_MINI_FACE_REINFORCE=1.
    """
    raw = os.environ.get("REACHY_MINI_FACE_REINFORCE", "0").strip().lower()
    if raw in {"1", "true", "yes", "on", "enable", "enabled"}:
        return True
    return False


def face_auto_confirm_enabled() -> bool:
    """Skip conversational confirmation and confirm on strong votes (default off).

    Useful while validating a new recognition backend (e.g. InsightFace) before
    the spoken confirmation loop is wired. Opt in with REACHY_MINI_FACE_AUTO_CONFIRM=1.
    """
    raw = os.environ.get("REACHY_MINI_FACE_AUTO_CONFIRM", "0").strip().lower()
    return raw in {"1", "true", "yes", "on", "enable", "enabled"}


def active_face_detector() -> str:
    """Return the configured Stage-1 detector name (`yolo` or a DeepFace rollback backend)."""
    requested = os.environ.get("REACHY_MINI_FACE_DETECTOR", _DEFAULT_DETECTOR).strip().lower()
    if not requested:
        return _DEFAULT_DETECTOR
    if requested in _REFUSED_DETECTORS or requested not in _ALLOWED_DETECTORS:
        logger.warning("Ignoring face detector %r; using %s", requested, _DEFAULT_DETECTOR)
        return _DEFAULT_DETECTOR
    if requested in {_DEEPFACE_SSD_ROLLBACK, _LEGACY_SSD_ALIAS}:
        return _DEEPFACE_SSD_ROLLBACK
    return requested


def detector_backend() -> str:
    """Map the active detector to a DeepFace backend name when not using YOLO."""
    active = active_face_detector()
    if active == _DEEPFACE_SSD_ROLLBACK:
        return "ssd"
    return active


def _extract_faces(image: NDArray[np.uint8]) -> list[dict[str, Any]]:
    from deepface import DeepFace

    faces = DeepFace.extract_faces(
        img_path=image,
        detector_backend=detector_backend(),
        enforce_detection=False,
        align=False,
    )
    return faces if isinstance(faces, list) else []


def _detect_face_boxes_deepface(frame: NDArray[np.uint8]) -> list[tuple[int, int, int, int, float]]:
    """DeepFace SSD (or other DeepFace backend) path kept for rollback only."""
    image = np.asarray(frame)
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        return []
    height, width = image.shape[:2]
    scale = min(1.0, 640.0 / max(height, width))
    small = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
    faces = _extract_faces(cast("NDArray[np.uint8]", small))
    scale_x, scale_y = width / small.shape[1], height / small.shape[0]
    found: list[tuple[int, int, int, int, float]] = []
    for face in faces:
        area = face.get("facial_area")
        if not isinstance(area, dict):
            continue
        try:
            x, y = float(area["x"]), float(area["y"])
            box_width, box_height = float(area["w"]), float(area["h"])
            confidence = float(face.get("confidence", 0.0))
        except (TypeError, ValueError, KeyError):
            continue
        if not np.isfinite(confidence) or confidence < 0.5:
            continue
        left, top = max(0, round(x * scale_x)), max(0, round(y * scale_y))
        right = min(width, round((x + box_width) * scale_x))
        bottom = min(height, round((y + box_height) * scale_y))
        if right > left and bottom > top:
            found.append((left, top, right - left, bottom - top, confidence))
    return found


def detect_face_boxes(frame: NDArray[np.uint8]) -> list[tuple[int, int, int, int, float]]:
    """Detect every face and return camera-coordinate boxes with confidence."""
    if active_face_detector() == _YOLO_DETECTOR:
        return face_yolo.detect_face_boxes_yolo(frame)
    return _detect_face_boxes_deepface(frame)


def _arcface_encode_bytes(shape: tuple[int, int, int], raw: bytes) -> bytes:
    """Child-process ArcFace encode so TensorFlow never freezes the WebRTC camera GIL."""
    for key, value in (
        ("OMP_NUM_THREADS", "1"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "1"),
        ("VECLIB_MAXIMUM_THREADS", "1"),
        ("NUMEXPR_NUM_THREADS", "1"),
        ("TF_NUM_INTRAOP_THREADS", "1"),
        ("TF_NUM_INTEROP_THREADS", "1"),
    ):
        os.environ.setdefault(key, value)
    try:
        import tensorflow as tf

        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except Exception:
        pass
    from deepface import DeepFace

    image = np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
    represented = DeepFace.represent(
        img_path=image,
        model_name=FACE_MODEL,
        detector_backend="skip",
        enforce_detection=False,
        align=False,
        normalization="ArcFace",
        l2_normalize=True,
    )
    if not isinstance(represented, list) or not represented or not isinstance(represented[0], dict):
        raise ValueError("Look toward the camera with one unobstructed face")
    vector = np.asarray(represented[0].get("embedding"), dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if vector.size == 0 or not np.isfinite(norm) or norm <= 0:
        raise ValueError("The face model returned an invalid embedding")
    return (vector / norm).astype(np.float32, copy=False).tobytes()


def _get_arcface_pool() -> ProcessPoolExecutor:
    global _arcface_pool
    with _arcface_pool_lock:
        if _arcface_pool is None:
            _arcface_pool = ProcessPoolExecutor(max_workers=1)
            atexit.register(_shutdown_arcface_pool)
        return _arcface_pool


def _shutdown_arcface_pool() -> None:
    global _arcface_pool
    with _arcface_pool_lock:
        pool = _arcface_pool
        _arcface_pool = None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


def warm_face_models() -> None:
    """Load YOLO in-process; warm the configured recognition backend."""
    use_yolo = active_face_detector() == _YOLO_DETECTOR
    use_insightface = face_backend() == "insightface"
    if not use_yolo or not use_insightface:
        _configure_tf_threads()
    if use_yolo:
        face_yolo.warm_yolo_face_model()
    else:
        from deepface import DeepFace

        DeepFace.build_model(model_name=detector_backend(), task="face_detector")
    if use_insightface:
        from reachy_mini_conversation_app.insightface_encoder import warm_insightface

        warm_insightface()
        logger.info("InsightFace recognition backend is ready (model=%s)", FACE_MODEL)
        return
    dummy = np.zeros((112, 112, 3), dtype=np.uint8)
    pool = _get_arcface_pool()
    pool.submit(_arcface_encode_bytes, dummy.shape, dummy.tobytes()).result(timeout=300)
    logger.info("ArcFace worker process is ready")


class FaceEncoder:
    """Embed an already cropped face (DeepFace ArcFace or InsightFace buffalo_l)."""

    def __init__(self, model_directory: Path) -> None:
        """Keep the on-device directory used for other local models."""
        self.model_directory = model_directory
        self.backend = face_backend()

    def encode(self, image: NDArray[np.uint8]) -> NDArray[np.float32]:
        """Return one L2-normalized recognition vector for a color face crop."""
        if image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("A color face image is required")
        if self.backend == "insightface":
            from reachy_mini_conversation_app.insightface_encoder import encode_face_crop

            return encode_face_crop(image)
        arr = np.ascontiguousarray(image, dtype=np.uint8)
        try:
            raw = (
                _get_arcface_pool()
                .submit(
                    _arcface_encode_bytes,
                    cast("tuple[int, int, int]", tuple(int(v) for v in arr.shape)),
                    arr.tobytes(),
                )
                .result(timeout=120)
            )
        except Exception as exc:
            raise ValueError(f"Face embedding unavailable: {exc}") from exc
        vector = np.frombuffer(raw, dtype=np.float32).copy()
        if vector.size == 0:
            raise ValueError("The face model returned an invalid embedding")
        return vector
