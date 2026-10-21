"""Camera-coordinate checks for YOLO and DeepFace-SSD rollback detection."""

from pathlib import Path

import numpy as np
import pytest

from reachy_mini_conversation_app import face_embeddings, face_yolo


@pytest.fixture(autouse=True)
def _reset_yolo_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test starts with a clean YOLO cache and default YOLO detector."""
    monkeypatch.setenv("REACHY_MINI_FACE_DETECTOR", "yolo")
    face_yolo._net = None
    face_yolo._net_path = None
    face_yolo._load_error = None


def test_active_detector_defaults_to_yolo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stage 1 uses YOLO unless an explicit rollback is requested."""
    monkeypatch.delenv("REACHY_MINI_FACE_DETECTOR", raising=False)
    assert face_embeddings.active_face_detector() == "yolo"


def test_deepface_ssd_rollback_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    """`ssd` and `deepface_ssd` both select the DeepFace SSD rollback path."""
    monkeypatch.setenv("REACHY_MINI_FACE_DETECTOR", "deepface_ssd")
    assert face_embeddings.active_face_detector() == "deepface_ssd"
    assert face_embeddings.detector_backend() == "ssd"
    monkeypatch.setenv("REACHY_MINI_FACE_DETECTOR", "ssd")
    assert face_embeddings.active_face_detector() == "deepface_ssd"


def test_yunet_and_opencv_detectors_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The active detector cannot silently fall back to YuNet or Haar."""
    monkeypatch.setenv("REACHY_MINI_FACE_DETECTOR", "yunet")
    assert face_embeddings.active_face_detector() == "yolo"
    monkeypatch.setenv("REACHY_MINI_FACE_DETECTOR", "opencv")
    assert face_embeddings.active_face_detector() == "yolo"
    monkeypatch.setenv("REACHY_MINI_FACE_DETECTOR", "retinaface")
    assert face_embeddings.active_face_detector() == "retinaface"


def test_yolo_routes_through_face_yolo(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default detector calls the OpenCV DNN YOLO path only."""
    called: list[tuple[int, ...]] = []

    def fake_yolo(frame: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        called.append(frame.shape)
        return [(10, 20, 30, 40, 0.9)]

    monkeypatch.setattr(face_yolo, "detect_face_boxes_yolo", fake_yolo)
    monkeypatch.setattr(
        face_embeddings,
        "_detect_face_boxes_deepface",
        lambda frame: (_ for _ in ()).throw(AssertionError("DeepFace path must not run")),
    )
    faces = face_embeddings.detect_face_boxes(np.zeros((240, 320, 3), dtype=np.uint8))
    assert called == [(240, 320, 3)]
    assert faces == [(10, 20, 30, 40, 0.9)]


def test_deepface_rollback_still_scales_boxes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Map a DeepFace box on the scaled frame back to camera pixels."""
    monkeypatch.setenv("REACHY_MINI_FACE_DETECTOR", "deepface_ssd")

    def extract(image: np.ndarray) -> list[dict[str, object]]:
        assert image.shape[1] == 640
        return [{"facial_area": {"x": 400, "y": -10, "w": 110, "h": 110}, "confidence": 0.92}]

    monkeypatch.setattr(face_embeddings, "_extract_faces", extract)
    faces = face_embeddings.detect_face_boxes(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert faces[0][:4] == (800, 0, 220, 200)
    assert faces[0][4] == pytest.approx(0.92)


def test_deepface_no_face_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty DeepFace detection leaves the tracker with nothing to follow."""
    monkeypatch.setenv("REACHY_MINI_FACE_DETECTOR", "deepface_ssd")
    monkeypatch.setattr(face_embeddings, "_extract_faces", lambda image: [])
    assert face_embeddings.detect_face_boxes(np.zeros((360, 640, 3), dtype=np.uint8)) == []


def test_deepface_several_faces_stay_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each DeepFace detection becomes its own box."""
    monkeypatch.setenv("REACHY_MINI_FACE_DETECTOR", "deepface_ssd")
    monkeypatch.setattr(
        face_embeddings,
        "_extract_faces",
        lambda image: [
            {"facial_area": {"x": 10, "y": 20, "w": 30, "h": 40}, "confidence": 0.8},
            {"facial_area": {"x": 100, "y": 20, "w": 30, "h": 40}, "confidence": 0.7},
            {"facial_area": {"x": 200, "y": 20, "w": 30, "h": 40}, "confidence": 0.6},
        ],
    )
    faces = face_embeddings.detect_face_boxes(np.zeros((240, 320, 3), dtype=np.uint8))
    assert [face[:4] for face in faces] == [(10, 20, 30, 40), (100, 20, 30, 40), (200, 20, 30, 40)]


def test_zero_confidence_deepface_box_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """A placeholder DeepFace detection must not become a tracked face."""
    monkeypatch.setenv("REACHY_MINI_FACE_DETECTOR", "deepface_ssd")
    monkeypatch.setattr(
        face_embeddings,
        "_extract_faces",
        lambda image: [{"facial_area": {"x": 0, "y": 0, "w": 320, "h": 240}, "confidence": 0.0}],
    )
    assert face_embeddings.detect_face_boxes(np.zeros((240, 320, 3), dtype=np.uint8)) == []


def test_yolo_missing_model_returns_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing ONNX file must not raise; detection returns no boxes."""
    monkeypatch.setenv("REACHY_MINI_YOLO_FACE_MODEL", str(tmp_path / "missing.onnx"))
    assert face_yolo.detect_face_boxes_yolo(np.zeros((240, 320, 3), dtype=np.uint8)) == []
    assert face_yolo._load_error is not None


def test_yolo_inference_error_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """A forward-pass failure must not crash the camera loop."""

    class BrokenNet:
        def setInput(self, blob: object) -> None:
            return None

        def forward(self) -> object:
            raise RuntimeError("boom")

    monkeypatch.setattr(face_yolo, "_get_net", lambda model_path=None: BrokenNet())
    assert face_yolo.detect_face_boxes_yolo(np.zeros((240, 320, 3), dtype=np.uint8)) == []


def test_yolo_postprocess_scales_and_clips(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pad-to-square decoding maps YOLO centers back to camera pixels and clips edges."""

    class FakeNet:
        def setInput(self, blob: object) -> None:
            return None

        def forward(self) -> np.ndarray:
            # One face: center (400, 20) at 640 scale, size 80x80, high score.
            # After scale=2 (1280 square pad of 720x1280): left=720, top=-40 -> clip top=0.
            row = np.array([400.0, 20.0, 80.0, 80.0, 0.95], dtype=np.float32)
            return row.reshape(1, 5, 1)

    monkeypatch.setattr(face_yolo, "_get_net", lambda model_path=None: FakeNet())
    monkeypatch.setattr(face_yolo, "_confidence_threshold", lambda: 0.5)
    monkeypatch.setattr(face_yolo, "_iou_threshold", lambda: 0.7)
    monkeypatch.setattr(
        face_yolo.cv2.dnn,
        "NMSBoxes",
        lambda boxes, scores, conf, iou: np.array([[0]], dtype=np.int32),
    )
    faces = face_yolo.detect_face_boxes_yolo(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert len(faces) == 1
    x, y, w, h, score = faces[0]
    assert (x, y) == (720, 0)
    assert w == 160
    assert h == 120  # box height 160 starting at -40, clipped into frame height 720
    assert score == pytest.approx(0.95)


def test_yolo_multiple_faces_after_nms(monkeypatch: pytest.MonkeyPatch) -> None:
    """NMS-selected detections stay as separate camera boxes."""

    class FakeNet:
        def setInput(self, blob: object) -> None:
            return None

        def forward(self) -> np.ndarray:
            rows = np.zeros((3, 5), dtype=np.float32)
            rows[0] = [100.0, 100.0, 40.0, 40.0, 0.9]
            rows[1] = [300.0, 100.0, 40.0, 40.0, 0.85]
            rows[2] = [500.0, 100.0, 40.0, 40.0, 0.8]
            return rows.T[np.newaxis, ...]

    monkeypatch.setattr(face_yolo, "_get_net", lambda model_path=None: FakeNet())
    monkeypatch.setattr(face_yolo, "_confidence_threshold", lambda: 0.5)
    monkeypatch.setattr(face_yolo, "_iou_threshold", lambda: 0.7)
    monkeypatch.setattr(
        face_yolo.cv2.dnn,
        "NMSBoxes",
        lambda boxes, scores, conf, iou: np.array([0, 1, 2], dtype=np.int32),
    )
    faces = face_yolo.detect_face_boxes_yolo(np.zeros((640, 640, 3), dtype=np.uint8))
    assert [face[:4] for face in faces] == [(80, 80, 40, 40), (280, 80, 40, 40), (480, 80, 40, 40)]


def test_yolo_onnx_loads_when_model_present() -> None:
    """Installed OpenCV must load the verified Lindevs ONNX and run one forward."""
    path = face_yolo.default_yolo_model_path()
    if not path.is_file():
        pytest.skip(f"YOLO ONNX not present at {path}")
    face_yolo._net = None
    face_yolo._net_path = None
    face_yolo._load_error = None
    face_yolo.warm_yolo_face_model(path)
    assert face_yolo._net is not None
    assert face_yolo._load_error is None
    # Blank frame: no crash; typically zero faces.
    faces = face_yolo.detect_face_boxes_yolo(np.zeros((480, 640, 3), dtype=np.uint8))
    assert isinstance(faces, list)
