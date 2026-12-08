"""Hardware-free Phase A tests for the shared DoA observation service."""

from __future__ import annotations
import math
import time
import threading
from typing import Any
from http.server import HTTPServer, BaseHTTPRequestHandler
from unittest.mock import MagicMock

import pytest

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.group_attention import SoundDirectionReader
from reachy_mini_conversation_app.active_speaker_doa import DoAHintPoller
from reachy_mini_conversation_app.attention.doa_observation_service import (
    SharedDoAService,
    observation_to_hint,
    get_shared_doa_service,
    reset_shared_doa_services_for_tests,
)
from reachy_mini_conversation_app.attention.speaker_evidence_adapter import (
    DoAFaceClaim,
    AudioObservation,
    VisualObservation,
    SpeakerEvidenceAdapter,
)


@pytest.fixture(autouse=True)
def _reset_doa_services() -> None:
    reset_shared_doa_services_for_tests()
    yield
    reset_shared_doa_services_for_tests()


class _DoAHandler(BaseHTTPRequestHandler):
    state: dict[str, Any] = {"payload": {"angle": math.pi / 2, "speech_detected": True}, "delay": 0.0, "fail": False}

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") != "/api/state/doa":
            self.send_response(404)
            self.end_headers()
            return
        delay = float(self.state.get("delay") or 0.0)
        if delay > 0:
            time.sleep(delay)
        if self.state.get("fail"):
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"fail")
            return
        body = json_bytes(self.state.get("payload") or {})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return


def json_bytes(payload: dict[str, Any]) -> bytes:
    """Encode a payload as UTF-8 JSON bytes."""
    import json

    return json.dumps(payload).encode("utf-8")


@pytest.fixture()
def doa_http_server() -> tuple[str, _DoAHandler]:
    """Run a local fake DoA HTTP server and yield its URL and handler."""
    server = HTTPServer(("127.0.0.1", 0), _DoAHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}/api/state/doa"
    _DoAHandler.state = {
        "payload": {"angle": math.pi / 2, "speech_detected": True},
        "delay": 0.0,
        "fail": False,
    }
    try:
        yield url, _DoAHandler
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


def test_successful_polling_and_live_status(doa_http_server: tuple[str, type]) -> None:
    """Successful polling reports LIVE status."""
    url, _ = doa_http_server
    service = SharedDoAService(url, poll_hz=20.0, timeout_s=0.5, stale_after_s=1.0)
    service.acquire()
    try:
        deadline = time.monotonic() + 2.0
        obs = service.snapshot()
        while time.monotonic() < deadline and obs.status != "LIVE":
            time.sleep(0.05)
            obs = service.snapshot()
        assert obs.status == "LIVE"
        assert obs.speech_detected is True
        assert obs.angle_rad == pytest.approx(math.pi / 2)
        assert obs.coordinate_frame.startswith("robot_head_relative")
        assert obs.poll_success_count >= 1
        assert obs.age_s < 1.0
    finally:
        service.release()


def test_timeout_failure_backoff_and_recovery(doa_http_server: tuple[str, type]) -> None:
    """Poll timeouts are counted, backed off and recovered from."""
    url, handler = doa_http_server
    service = SharedDoAService(url, poll_hz=10.0, timeout_s=0.05, stale_after_s=0.4)
    service.acquire()
    try:
        # Force timeouts.
        handler.state["delay"] = 0.2
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and service.snapshot().poll_timeout_count < 1:
            time.sleep(0.05)
        assert service.snapshot().poll_timeout_count >= 1
        # Recover.
        handler.state["delay"] = 0.0
        handler.state["payload"] = {"angle": 0.2, "speech_detected": True}
        deadline = time.monotonic() + 3.0
        obs = service.snapshot()
        while time.monotonic() < deadline and not (
            obs.status == "LIVE" and obs.angle_rad is not None and abs(obs.angle_rad - 0.2) < 1e-6
        ):
            time.sleep(0.05)
            obs = service.snapshot()
        assert obs.status == "LIVE"
        assert obs.angle_rad == pytest.approx(0.2)
    finally:
        service.release()


def test_stale_direction_expires_and_silence_keeps_last_known(doa_http_server: tuple[str, type]) -> None:
    """A stale direction expires while silence keeps the last known angle."""
    url, handler = doa_http_server
    service = SharedDoAService(url, poll_hz=20.0, timeout_s=0.5, stale_after_s=0.25)
    service.acquire()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and service.snapshot().status != "LIVE":
            time.sleep(0.05)
        assert service.snapshot().status == "LIVE"
        # Silence: speech false but angle retained as last_known; LIVE speech flag false.
        handler.state["payload"] = {"angle": 1.0, "speech_detected": False}
        deadline = time.monotonic() + 2.0
        obs = service.snapshot()
        while time.monotonic() < deadline and obs.speech_detected:
            time.sleep(0.05)
            obs = service.snapshot()
        assert obs.status == "LIVE"
        assert obs.speech_detected is False
        assert obs.last_known_angle_rad == pytest.approx(1.0)
        # Stop poller and wait for STALE.
        service.release()
        # Hold a second acquire/release edge: inject old timestamp.
        service.inject_for_tests(angle_rad=1.0, speech_detected=False, ok=True, received_mono=time.monotonic() - 1.0)
        stale = service.snapshot()
        assert stale.status == "STALE"
        assert stale.angle_rad is None  # not current
        assert stale.speech_detected is False
        assert stale.last_known_angle_rad == pytest.approx(1.0)
    finally:
        # ensure released
        while service._refs > 0:
            service.release()


def test_two_consumers_share_one_poller_no_overlap(doa_http_server: tuple[str, type]) -> None:
    """Two DoA consumers share one poller without overlapping requests."""
    url, _ = doa_http_server
    a = DoAHintPoller(url, interval_s=0.1, timeout_s=0.5)
    b_robot = MagicMock()
    b_robot.client.host = "127.0.0.1"
    # Point SoundDirectionReader at the same ephemeral server host/port.
    host_port = url.split("://", 1)[1].split("/api", 1)[0]
    host, port_s = host_port.rsplit(":", 1)
    b_robot.client.host = host
    b_robot.client.port = int(port_s)
    b_robot.get_current_head_pose.return_value = create_head_pose(yaw=0.0, degrees=False)
    reader = SoundDirectionReader(b_robot)
    a.start()
    try:
        # Same shared service instance.
        assert a._service is reader._service
        deadline = time.monotonic() + 2.0
        hint = a.snapshot()
        while time.monotonic() < deadline and not hint.ok:
            time.sleep(0.05)
            hint = a.snapshot()
        assert hint.ok
        # Only one background poller thread for the URL.
        svc = get_shared_doa_service(url)
        assert svc.is_running
        assert svc._refs >= 2
        poller = svc._thread
        completed = svc.snapshot().poll_success_count
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and svc.snapshot().poll_success_count < completed + 2:
            time.sleep(0.02)
        assert svc.snapshot().poll_success_count >= completed + 2
        assert svc._thread is poller
    finally:
        a.stop()
        reader.close()
    observation = svc.snapshot()
    assert not observation.polling
    assert not observation.in_flight


def test_doa_only_never_verified_speaker() -> None:
    """DoA alone never marks a speaker as verified."""
    adapter = SpeakerEvidenceAdapter()
    packet = adapter.adapt(
        audio=AudioObservation(
            speech_detected=True,
            doa_angle_rad=1.2,
            timestamp_mono=time.monotonic(),
            ok=True,
        ),
        visual=VisualObservation(people=(), timestamp_mono=time.monotonic()),
        doa_claim=DoAFaceClaim(
            track_id=None,
            confident=False,
            scene="offscreen_speaker",
            reason="speech held but no visible face tracks",
        ),
    )
    assert packet.verified is False
    assert packet.offscreen_speech is True
    assert not packet.verified


def test_observation_to_hint_hides_stale_speech() -> None:
    """Converting a stale observation to a hint hides its speech and angle."""
    service = SharedDoAService("http://127.0.0.1:9/api/state/doa", stale_after_s=0.2)
    service.inject_for_tests(angle_rad=0.5, speech_detected=True, ok=True, received_mono=time.monotonic() - 1.0)
    obs = service.snapshot()
    assert obs.status == "STALE"
    hint = observation_to_hint(obs)
    assert hint.ok is False
    assert hint.speech_detected is False
    assert hint.angle_rad is None


def test_yaw_convention_left_center_right_bins() -> None:
    """ReSpeaker head-relative: 0≈left … π/2≈front … π≈right."""

    def bin_label(angle_rad: float | None) -> str:
        if angle_rad is None or not math.isfinite(angle_rad):
            return "?"
        a = abs(float(angle_rad))
        if a < (math.pi / 2) - 0.35:
            return "LEFT"
        if a > (math.pi / 2) + 0.35:
            return "RIGHT"
        return "CENTER"

    assert bin_label(0.05) == "LEFT"
    assert bin_label(math.pi / 2) == "CENTER"
    assert bin_label(math.pi - 0.05) == "RIGHT"
