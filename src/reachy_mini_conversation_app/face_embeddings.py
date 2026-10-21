"""Face detection (YOLO by default) and DeepFace ArcFace embeddings."""

import os
import logging
from typing import Any
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app import face_yolo


logger = logging.getLogger(__name__)
_detector_error: str | None = None

FACE_MODEL = "ArcFace"
LEGACY_FACE_MODEL = "sface-2021dec"
# Live name / re-ID match on L2-normalized ArcFace vectors (cosine similarity).
# DeepFace's published ArcFace cosine-distance threshold is 0.68 → similarity 0.32.
# Cosine 0.90 is unrealistically high for webcam pose/lighting (same person often 0.4–0.6).
# Default 0.45 is stricter than DeepFace while still matching live returns; override with
# REACHY_MINI_FACE_SIMILARITY (0–1). Re-enroll "same face" uses the same floor.
def _similarity_threshold() -> float:
    raw = os.environ.get("REACHY_MINI_FACE_SIMILARITY", "").strip()
    if not raw:
        return 0.45
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring invalid REACHY_MINI_FACE_SIMILARITY=%r; using 0.45", raw)
        return 0.45
    return min(0.95, max(0.20, value))


FACE_SIMILARITY_THRESHOLD = _similarity_threshold()
FACE_MATCH_MARGIN = 0.05
FACE_RECOGNITION_INTERVAL = 0.4
FACE_MATCH_VOTES = 2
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
    """Return the DeepFace detector backend used only for the SSD rollback path."""
    active = active_face_detector()
    if active == _YOLO_DETECTOR:
        return "ssd"
    if active == _DEEPFACE_SSD_ROLLBACK:
        return "ssd"
    return active


def _extract_faces(image: NDArray[np.uint8]) -> list[dict[str, Any]]:
    """Run one DeepFace detection. The library keeps the detector loaded."""
    global _detector_error
    if _detector_error is not None:
        return []
    from deepface import DeepFace

    try:
        extracted = DeepFace.extract_faces(
            img_path=image,
            detector_backend=detector_backend(),
            enforce_detection=False,
            align=False,
            color_face="bgr",
            normalize_face=False,
        )
    except Exception as exc:
        _detector_error = str(exc)
        logger.warning("DeepFace detection unavailable: %s", exc)
        return []
    if not isinstance(extracted, list) or (extracted and isinstance(extracted[0], list)):
        return []
    return [face for face in extracted if isinstance(face, dict)]


def _detect_face_boxes_deepface(frame: NDArray[np.uint8]) -> list[tuple[int, int, int, int, float]]:
    """DeepFace SSD (or other DeepFace backend) path kept for rollback only."""
    image = np.asarray(frame)
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        return []
    height, width = image.shape[:2]
    scale = min(1.0, 640.0 / max(height, width))
    small = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
    faces = _extract_faces(small)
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


def warm_face_models() -> None:
    """Load the active detector and ArcFace once, before the camera loop needs them."""
    if active_face_detector() == _YOLO_DETECTOR:
        face_yolo.warm_yolo_face_model()
    else:
        from deepface import DeepFace

        DeepFace.build_model(model_name=detector_backend(), task="face_detector")
    from deepface import DeepFace

    DeepFace.build_model(model_name=FACE_MODEL, task="facial_recognition")


class FaceEncoder:
    """Embed an already cropped face with ArcFace, without detecting it again."""

    def __init__(self, model_directory: Path) -> None:
        """Keep the on-device directory used for other local models."""
        self.model_directory = model_directory

    def encode(self, image: NDArray[np.uint8]) -> NDArray[np.float32]:
        """Return one L2-normalized ArcFace vector for a color face crop."""
        if image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("A color face image is required")
        from deepface import DeepFace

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
        return vector / norm
