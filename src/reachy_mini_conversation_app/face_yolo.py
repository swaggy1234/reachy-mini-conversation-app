"""YOLOv8n-Face (Lindevs) detection via OpenCV DNN. No ONNX Runtime required."""

import os
import logging
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


logger = logging.getLogger(__name__)

YOLO_FACE_ONNX_NAME = "yolov8n-face-lindevs.onnx"
YOLO_FACE_ONNX_SHA256 = "8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414"
YOLO_FACE_SOURCE_URL = "https://github.com/lindevs/yolov8-face/releases/latest/download/yolov8n-face-lindevs.onnx"
YOLO_FACE_LICENSE = "MIT (https://github.com/lindevs/yolov8-face); trained from YOLOv8 initial weights on WIDER Face"
YOLO_INPUT_SIZE = 640
# 0.40 was too loose on wireless H.264 (reflections / posters / noise → ghost boxes).
_DEFAULT_CONFIDENCE = 0.55
_DEFAULT_IOU = 0.55

_net: cv2.dnn.Net | None = None
_net_path: Path | None = None
_load_error: str | None = None


def default_yolo_model_path() -> Path:
    """Return the default on-disk ONNX path under the local (gitignored) cache."""
    override = os.environ.get("REACHY_MINI_YOLO_FACE_MODEL", "").strip()
    if override:
        return Path(override)
    root = Path(__file__).resolve().parents[2]
    return root / "cache" / "reachy-instance" / "models" / "faces" / YOLO_FACE_ONNX_NAME


def _confidence_threshold() -> float:
    raw = os.environ.get("REACHY_MINI_YOLO_FACE_CONFIDENCE", "").strip()
    if not raw:
        return _DEFAULT_CONFIDENCE
    try:
        value = float(raw)
    except ValueError:
        return _DEFAULT_CONFIDENCE
    if not np.isfinite(value) or value <= 0 or value > 1:
        return _DEFAULT_CONFIDENCE
    return value


def _iou_threshold() -> float:
    raw = os.environ.get("REACHY_MINI_YOLO_FACE_IOU", "").strip()
    if not raw:
        return _DEFAULT_IOU
    try:
        value = float(raw)
    except ValueError:
        return _DEFAULT_IOU
    if not np.isfinite(value) or value <= 0 or value > 1:
        return _DEFAULT_IOU
    return value


def warm_yolo_face_model(model_path: Path | None = None) -> None:
    """Load the ONNX detector once so the first camera frame is not cold."""
    _get_net(model_path)


def _get_net(model_path: Path | None = None) -> cv2.dnn.Net | None:
    """Return a cached OpenCV DNN net, or None when the model cannot be used."""
    global _net, _net_path, _load_error
    path = default_yolo_model_path() if model_path is None else Path(model_path)
    if _load_error is not None and _net_path == path:
        return None
    if _net is not None and _net_path == path:
        return _net
    if not path.is_file():
        _load_error = f"YOLO face model missing at {path}"
        _net = None
        _net_path = path
        logger.warning("%s", _load_error)
        return None
    try:
        net = cv2.dnn.readNetFromONNX(str(path))
        blob = cv2.dnn.blobFromImage(
            np.zeros((YOLO_INPUT_SIZE, YOLO_INPUT_SIZE, 3), dtype=np.uint8),
            scalefactor=1 / 255.0,
            size=(YOLO_INPUT_SIZE, YOLO_INPUT_SIZE),
            swapRB=True,
        )
        net.setInput(blob)
        net.forward()
    except Exception as exc:
        _load_error = f"OpenCV DNN could not load YOLO face model {path}: {exc}"
        _net = None
        _net_path = path
        logger.warning("%s", _load_error)
        return None
    _net = net
    _net_path = path
    _load_error = None
    logger.info("Loaded YOLO face detector from %s", path)
    return _net


def detect_face_boxes_yolo(frame: NDArray[np.uint8]) -> list[tuple[int, int, int, int, float]]:
    """Detect faces and return full-resolution (x, y, w, h, confidence) boxes."""
    image = np.asarray(frame)
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        return []
    net = _get_net()
    if net is None:
        return []
    height, width = image.shape[:2]
    length = max(height, width)
    if length <= 0:
        return []
    # Resize-then-pad to 640². Never allocate a full-resolution square (e.g. 1280²)
    # just so blobFromImage can shrink it again — that copy starved the WebRTC camera thread.
    scale = length / float(YOLO_INPUT_SIZE)
    new_w = max(1, int(round(width / scale)))
    new_h = max(1, int(round(height / scale)))
    try:
        resized = (
            image
            if (new_w == width and new_h == height)
            else cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        )
        padded = np.zeros((YOLO_INPUT_SIZE, YOLO_INPUT_SIZE, 3), dtype=np.uint8)
        padded[0:new_h, 0:new_w] = resized
        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1 / 255.0,
            size=(YOLO_INPUT_SIZE, YOLO_INPUT_SIZE),
            swapRB=True,
        )
        net.setInput(blob)
        outputs = net.forward()
    except Exception as exc:
        logger.warning("YOLO face inference failed: %s", exc)
        return []

    if not isinstance(outputs, np.ndarray) or outputs.ndim != 3 or outputs.shape[0] < 1:
        return []
    # Upstream OpenCV example always treats the raw plane as (5, N) then transpose to (N, 5).
    # Use shape[0] == 5 so a small N (e.g. 3 faces) still transposes correctly.
    rows = np.asarray(outputs[0], dtype=np.float32)
    if rows.ndim != 2:
        return []
    if rows.shape[0] == 5:
        rows = rows.T
    if rows.shape[1] < 5:
        return []

    confidence = _confidence_threshold()
    boxes: list[list[float]] = []
    scores: list[float] = []
    for row in rows:
        score = float(np.max(row[4:]))
        if not np.isfinite(score) or score < confidence:
            continue
        box_w = float(row[2]) * scale
        box_h = float(row[3]) * scale
        left = (float(row[0]) - 0.5 * float(row[2])) * scale
        top = (float(row[1]) - 0.5 * float(row[3])) * scale
        if not all(np.isfinite(value) for value in (left, top, box_w, box_h)):
            continue
        boxes.append([left, top, box_w, box_h])
        scores.append(score)

    if not boxes:
        return []
    try:
        indices = cv2.dnn.NMSBoxes(boxes, scores, confidence, _iou_threshold())
    except Exception as exc:
        logger.warning("YOLO NMS failed: %s", exc)
        return []
    if indices is None or len(indices) == 0:
        return []

    found: list[tuple[int, int, int, int, float]] = []
    for index in np.asarray(indices).reshape(-1):
        left, top, box_w, box_h = boxes[int(index)]
        x1 = max(0, round(left))
        y1 = max(0, round(top))
        x2 = min(width, round(left + box_w))
        y2 = min(height, round(top + box_h))
        if x2 > x1 and y2 > y1:
            found.append((x1, y1, x2 - x1, y2 - y1, scores[int(index)]))
    return found
