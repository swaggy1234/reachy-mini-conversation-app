"""The robot-side launcher is inert: it holds the app slot, serves the panel page and never moves or listens."""

import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock


ROOT = Path(__file__).resolve().parents[1] / "robot_app"


def test_launcher_is_inert_and_packaged(monkeypatch):
    """No media backend, a panel URL, a packaged panel page, and no robot calls while running."""
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    sys.modules.pop("reachy_mini_multi_face_detection.main", None)
    from reachy_mini_multi_face_detection.main import FaceInsightLauncher

    assert FaceInsightLauncher.request_media_backend == "no_media"
    assert FaceInsightLauncher.custom_app_url == "http://0.0.0.0:8043"
    page = (ROOT / "src" / "reachy_mini_multi_face_detection" / "static" / "index.html").read_text()
    assert "http://127.0.0.1:8765/" in page
    app = FaceInsightLauncher.__new__(FaceInsightLauncher)
    app.logger = MagicMock()
    robot = MagicMock()
    stop = threading.Event()
    worker = threading.Thread(target=app.run, args=(robot, stop))
    worker.start()
    stop.set()
    worker.join(timeout=2)
    assert not worker.is_alive()
    assert robot.method_calls == [] and robot.mock_calls == []  # Never commands the robot.
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert "reachy_mini_multi_face_detection.main:FaceInsightLauncher" in pyproject


def test_daemon_style_module_run_starts_the_launcher(monkeypatch):
    """`python -m <package>.main` (how the daemon starts apps) must run the launcher, not exit at once."""
    import runpy

    from reachy_mini.apps.app import ReachyMiniApp

    calls = []
    monkeypatch.setattr(ReachyMiniApp, "wrapped_run", lambda self, *a, **k: calls.append(type(self).__name__))
    runpy.run_module("reachy_mini_multi_face_detection.main", run_name="__main__")
    assert calls == ["FaceInsightLauncher"]
