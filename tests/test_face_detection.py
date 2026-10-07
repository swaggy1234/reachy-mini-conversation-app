"""Camera-coordinate regression checks for neural face detection."""

from unittest.mock import Mock

import numpy as np
import pytest

from reachy_mini_conversation_app import people


def test_detection_clips_edge_faces_and_restores_camera_coordinates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep detector output usable by the calibrated head controller."""
    detector = Mock()
    # YuNet can report a face extending beyond an image edge.
    detector.detect.return_value = (1, np.array([[400, -10, 110, 110, *([0] * 10), 0.92]], dtype=np.float32))
    monkeypatch.setattr(people, "_detector", detector)
    faces = people._detect_faces(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert faces[0][:4] == (800, 0, 220, 200)
    assert faces[0][4] == pytest.approx(0.92)
    detector.setInputSize.assert_called_once_with((640, 360))


def test_no_face_returns_no_tracking_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep detector output usable by the calibrated head controller."""
    detector = Mock()
    detector.detect.return_value = (0, None)
    monkeypatch.setattr(people, "_detector", detector)
    assert people._detect_faces(np.zeros((360, 640, 3), dtype=np.uint8)) == []
