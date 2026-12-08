"""Hardware-free tests for the read-only Person Intelligence Dashboard."""

from __future__ import annotations
import json
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini_conversation_app.people import PeopleGaze
from reachy_mini_conversation_app.identity import LocalIdentityStore
from reachy_mini_conversation_app.dashboard import DashboardRouter
from reachy_mini_conversation_app.identity_observability import (
    CameraHealth,
    TrackSnapshot,
    get_observatory,
    label_from_evidence,
    reset_observatory_for_tests,
)


def test_label_unknown_without_name_or_votes() -> None:
    """A face with no name and no votes is labelled UNKNOWN."""
    assert (
        label_from_evidence(
            identity_name=None,
            identity_id=None,
            vote_name=None,
            votes=0,
            match_votes_required=2,
        )
        == "UNKNOWN"
    )


def test_label_candidate_with_partial_votes() -> None:
    """A face with partial votes is labelled CANDIDATE."""
    assert (
        label_from_evidence(
            identity_name=None,
            identity_id=None,
            vote_name="Ada",
            votes=1,
            match_votes_required=2,
        )
        == "CANDIDATE"
    )


def test_label_confirmed_with_persistent_id() -> None:
    """A face with a persistent identity id and enough votes is labelled CONFIRMED."""
    assert (
        label_from_evidence(
            identity_name="Ada",
            identity_id=7,
            vote_name="Ada",
            votes=2,
            match_votes_required=2,
        )
        == "CONFIRMED"
    )


def test_event_buffer_is_bounded_and_redacts_vectors() -> None:
    """The event buffer stays bounded and redacts embeddings and crops."""
    obs = reset_observatory_for_tests()
    for index in range(600):
        obs.emit(
            "track_arrived",
            "new_visible_face",
            track_id=index,
            detail={"embedding": [0.1, 0.2], "crop": "secret", "ok": True},
        )
    events = obs.events_since(0, limit=1000)
    assert len(events) <= 500
    assert "embedding" not in events[-1]["detail"]
    assert "crop" not in events[-1]["detail"]
    assert events[-1]["detail"]["ok"] is True


def test_empty_db_profiles_and_facts(tmp_path) -> None:
    """An empty identity store returns no profiles or facts."""
    store = LocalIdentityStore(tmp_path)
    assert store.list_profile_summaries() == []
    assert store.list_fact_summaries() == []
    assert store.has_face_profiles() is False


def test_three_unknown_tracks_remain_unnamed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Acceptance fixture: three faces stay UNKNOWN with distinct track IDs; no profiles."""
    reset_observatory_for_tests()
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot = MagicMock()
    robot.media.camera.calibration_only = False
    robot.media.get_frame.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
    robot.get_current_head_pose.return_value = np.eye(4, dtype=np.float64)
    boxes = [
        (100, 200, 80, 100, 0.9),
        (500, 220, 80, 100, 0.9),
        (900, 210, 80, 100, 0.9),
    ]
    monkeypatch.setattr("reachy_mini_conversation_app.people._detect_faces", lambda frame: boxes)
    tracker = PeopleGaze(robot, MagicMock(), instance_path=None)
    tracker._step()  # provisional
    tracker._step()
    ids = [track.id for track in tracker.tracks() if track.visible]
    assert ids == [1, 2, 3]
    assert all(track.identity_name is None for track in tracker.tracks())
    assert all(track.identity_id is None for track in tracker.tracks())
    payload = get_observatory().tracks_payload()
    labels = {row["track_id"]: row["label"] for row in payload["tracks"]}
    assert labels[1] == "UNKNOWN"
    assert labels[2] == "UNKNOWN"
    assert labels[3] == "UNKNOWN"
    arrivals = [event for event in get_observatory().events_since(0) if event["kind"] == "track_arrived"]
    assert len(arrivals) >= 3


class _FakeHandler:
    """Minimal stand-in for BaseHTTPRequestHandler used by DashboardRouter tests."""

    def __init__(self, *, path: str, method: str = "GET", headers: dict | None = None, body: bytes = b"") -> None:
        self.path = path
        self.command = method
        self.headers = headers or {"Host": "127.0.0.1:8765"}
        self.client_address = ("127.0.0.1", 12345)
        self.rfile = __import__("io").BytesIO(body)
        self.wfile = __import__("io").BytesIO()
        self.status: int | None = None
        self.response_headers: dict[str, str] = {}

    def send_response(self, code: int, message: str | None = None) -> None:
        self.status = code

    def send_header(self, keyword: str, value: str) -> None:
        self.response_headers[keyword] = value

    def end_headers(self) -> None:
        return

    def send_error(self, code: int, message: str | None = None) -> None:
        self.status = code


def test_dashboard_requires_auth_and_localhost(tmp_path) -> None:
    """Dashboard API routes require a session token and a localhost host."""
    obs = reset_observatory_for_tests()
    store = LocalIdentityStore(tmp_path)
    router = DashboardRouter(identity_store_provider=lambda: store)

    unauthorized = _FakeHandler(path="/api/people")
    router.handle(unauthorized)  # type: ignore[arg-type]
    assert unauthorized.status == 401

    bad_body = b'{"token":"nope"}'
    bad_login = _FakeHandler(
        path="/api/session/login",
        method="POST",
        headers={"Host": "127.0.0.1:8765", "Content-Length": str(len(bad_body))},
        body=bad_body,
    )
    router.handle(bad_login)  # type: ignore[arg-type]
    assert bad_login.status == 401

    token_body = json.dumps({"token": obs.session_token}).encode()
    login = _FakeHandler(
        path="/api/session/login",
        method="POST",
        headers={"Host": "127.0.0.1:8765", "Content-Length": str(len(token_body))},
        body=token_body,
    )
    router.handle(login)  # type: ignore[arg-type]
    assert login.status == 200
    cookie = login.response_headers.get("Set-Cookie", "")
    assert "reachy_dash_session=" in cookie
    session = cookie.split("reachy_dash_session=")[1].split(";")[0]

    people = _FakeHandler(
        path="/api/people",
        headers={"Host": "127.0.0.1:8765", "Cookie": f"reachy_dash_session={session}"},
    )
    router.handle(people)  # type: ignore[arg-type]
    assert people.status == 200
    people_payload = json.loads(people.wfile.getvalue().decode())
    assert people_payload["empty"] is True
    assert people_payload["profiles"] == []

    tracks = _FakeHandler(
        path="/api/tracks",
        headers={"Host": "127.0.0.1:8765", "Cookie": f"reachy_dash_session={session}"},
    )
    router.handle(tracks)  # type: ignore[arg-type]
    assert tracks.status == 200
    assert "empty_db_note" in json.loads(tracks.wfile.getvalue().decode())

    assert not router.handles("/dashboard")

    remote = _FakeHandler(path="/api/people", headers={"Host": "127.0.0.1:8765"})
    remote.client_address = ("192.168.1.50", 9)
    router.handle(remote)  # type: ignore[arg-type]
    assert remote.status == 403


def test_face_reinforce_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Face reinforcement is disabled unless its env var is set to 1."""
    from reachy_mini_conversation_app.face_embeddings import face_reinforce_enabled

    monkeypatch.delenv("REACHY_MINI_FACE_REINFORCE", raising=False)
    assert face_reinforce_enabled() is False
    monkeypatch.setenv("REACHY_MINI_FACE_REINFORCE", "1")
    assert face_reinforce_enabled() is True
    monkeypatch.setenv("REACHY_MINI_FACE_REINFORCE", "0")
    assert face_reinforce_enabled() is False


def test_face_insight_renders_sdk_preview_and_identity_panel(monkeypatch) -> None:
    """The Face Insight page renders the SDK preview and identity panel hooks."""
    from reachy_mini_conversation_app.face_preview import FacePreview

    monkeypatch.setenv("REACHY_MINI_PREVIEW_MODE", "mjpeg")
    html = FacePreview()._page_html().decode("utf-8")
    assert "/overlay.json" in html
    assert "const SDK_PREVIEW = true;" in html
    assert "/api/identity-events" in html


def test_old_dashboard_url_reaches_face_insight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep old bookmarks and SDK stills available through the live preview routes."""
    from reachy_mini_conversation_app.face_preview import FacePreview

    class LocalTestServer(ThreadingHTTPServer):
        def __init__(self, address, handler):
            super().__init__((address[0], 0), handler)

    monkeypatch.setenv("REACHY_MINI_PREVIEW_MODE", "mjpeg")
    monkeypatch.setattr("reachy_mini_conversation_app.face_preview.ThreadingHTTPServer", LocalTestServer)
    preview = FacePreview()
    monkeypatch.setattr(preview._doa_hint, "start", lambda: None)
    preview.publish(np.zeros((32, 32, 3), dtype=np.uint8), [])
    preview.start()
    assert preview._server is not None
    conn = HTTPConnection(*preview._server.server_address, timeout=2)
    try:
        conn.request("GET", "/dashboard")
        redirect = conn.getresponse()
        assert redirect.status == 302
        assert redirect.getheader("Location") == "/"
        redirect.read()
        conn.request("GET", "/")
        dashboard = conn.getresponse()
        assert dashboard.status == 200
        page = dashboard.read().decode("utf-8")
        assert "Face Insight" in page
        assert "/api/people" in page
        assert "/api/identity-events" in page
        assert 'id="boxes"' in page
        assert "const SDK_PREVIEW = true;" in page
        conn.request("GET", "/raw.jpg")
        still = conn.getresponse()
        assert still.status == 200
        assert still.getheader("Content-Type") == "image/jpeg"
        assert still.read().startswith(b"\xff\xd8")
    finally:
        conn.close()
        preview.stop()


def test_dashboard_enroll_names_visible_track(tmp_path) -> None:
    """Dashboard enrollment names a visible track."""
    obs = reset_observatory_for_tests()
    store = LocalIdentityStore(tmp_path)
    people = MagicMock()
    people.name_track.return_value = {"track_id": 1, "display_name": "sraghvi", "profile_id": 1}
    router = DashboardRouter(identity_store_provider=lambda: store, people_provider=lambda: people)
    token_body = json.dumps({"token": obs.session_token}).encode()
    login = _FakeHandler(
        path="/api/session/login",
        method="POST",
        headers={"Host": "127.0.0.1:8765", "Content-Length": str(len(token_body))},
        body=token_body,
    )
    router.handle(login)  # type: ignore[arg-type]
    session = login.response_headers.get("Set-Cookie", "").split("reachy_dash_session=")[1].split(";")[0]
    body = json.dumps({"track_id": 1, "name": "sraghvi"}).encode()
    enroll = _FakeHandler(
        path="/api/enroll",
        method="POST",
        headers={
            "Host": "127.0.0.1:8765",
            "Cookie": f"reachy_dash_session={session}",
            "Content-Length": str(len(body)),
        },
        body=body,
    )
    router.handle(enroll)  # type: ignore[arg-type]
    assert enroll.status == 200
    payload = json.loads(enroll.wfile.getvalue().decode())
    assert payload["ok"] is True
    assert payload["display_name"] == "sraghvi"
    people.name_track.assert_called_once_with(1, "sraghvi")

    denied = _FakeHandler(
        path="/api/enroll",
        method="POST",
        headers={"Host": "127.0.0.1:8765", "Content-Length": str(len(body))},
        body=body,
    )
    router.handle(denied)  # type: ignore[arg-type]
    assert denied.status == 401


def test_camera_health_distinguishes_empty_scene_from_gap() -> None:
    """Camera health distinguishes an empty scene from a frame gap."""
    obs = reset_observatory_for_tests()
    obs.set_camera(CameraHealth(status="empty_scene", note="no faces", visible_faces=0))
    assert obs.diagnostics()["camera"]["status"] == "empty_scene"
    obs.set_camera(CameraHealth(status="gap", note="webrtc gap", camera_age_s=2.0))
    assert obs.diagnostics()["camera"]["status"] == "gap"


def test_track_snapshot_payload_has_no_vectors() -> None:
    """Track snapshot payloads carry no embedding vectors."""
    obs = reset_observatory_for_tests()
    obs.set_tracks(
        [
            TrackSnapshot(
                track_id=1,
                bounding_box=(1, 2, 3, 4),
                center=(2.5, 4.0),
                visible=True,
                state="visible",
                label="UNKNOWN",
                profile_id=None,
                display_name=None,
                similarity=None,
                votes=0,
                vote_name=None,
                appearance_generation=0,
                identity_seen_at=0.0,
                markers="",
            )
        ]
    )
    payload = obs.tracks_payload()
    dumped = json.dumps(payload)
    assert "embedding" not in dumped
    assert payload["tracks"][0]["label"] == "UNKNOWN"


def test_dashboard_gallery_lists_and_deletes_samples(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The gallery lists a person's samples and deletes one sample or a whole person (same-origin only)."""
    from reachy_mini_conversation_app.face_embeddings import FaceEncoder

    monkeypatch.setattr(
        FaceEncoder, "encode", lambda self, image: np.eye(128, dtype=np.float32)[int(image.mean()) % 128]
    )
    obs = reset_observatory_for_tests()
    store = LocalIdentityStore(tmp_path)
    store.enroll("Sraghvi", np.full((160, 160, 3), 0, dtype=np.uint8))
    store.enroll("Sraghvi", np.full((160, 160, 3), 0, dtype=np.uint8))
    store.enroll("Joe", np.full((160, 160, 3), 1, dtype=np.uint8))
    router = DashboardRouter(identity_store_provider=lambda: store)
    token = json.dumps({"token": obs.session_token}).encode()
    login = _FakeHandler(
        path="/api/session/login",
        method="POST",
        headers={"Host": "127.0.0.1:8765", "Content-Length": str(len(token))},
        body=token,
    )
    router.handle(login)  # type: ignore[arg-type]
    cookie = (
        "reachy_dash_session=" + login.response_headers["Set-Cookie"].split("reachy_dash_session=")[1].split(";")[0]
    )
    me = store.profile_id("Sraghvi")

    listing = _FakeHandler(
        path=f"/api/people/samples?profile_id={me}", headers={"Host": "127.0.0.1:8765", "Cookie": cookie}
    )
    router.handle(listing)  # type: ignore[arg-type]
    samples = json.loads(listing.wfile.getvalue())["samples"]
    assert listing.status == 200 and len(samples) == 2
    assert all(s["similarity_to_others"] == pytest.approx(1.0) for s in samples)

    def post(path: str, payload: dict, origin: str = "http://127.0.0.1:8765") -> _FakeHandler:
        body = json.dumps(payload).encode()
        h = _FakeHandler(
            path=path,
            method="POST",
            body=body,
            headers={"Host": "127.0.0.1:8765", "Origin": origin, "Cookie": cookie, "Content-Length": str(len(body))},
        )
        router.handle(h)  # type: ignore[arg-type]
        return h

    assert (
        post("/api/people/delete-sample", {"sample_id": samples[0]["sample_id"]}, origin="http://evil").status == 403
    )
    assert post("/api/people/delete-sample", {"sample_id": samples[0]["sample_id"]}).status == 200
    assert len(store.list_face_samples(me)) == 1
    assert post("/api/people/forget", {"profile_id": store.profile_id("Joe")}).status == 200
    assert [p["display_name"] for p in store.list_profile_summaries()] == ["Sraghvi"]


def test_neural_attention_route_is_served_and_read_only(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Serve the Neural Attention GET route read-only, reporting rule control even when hybrid is requested.

    The route must be reachable rather than swallowed by the /api/ dashboard.
    """
    import json as _json
    import time as _time

    from reachy_mini_conversation_app.face_preview import FacePreview

    class LocalTestServer(ThreadingHTTPServer):
        def __init__(self, address, handler):
            super().__init__((address[0], 0), handler)

    status = tmp_path / "neural_status.json"
    status.write_text(
        _json.dumps(
            {
                "written_at": _time.time(),
                "rule": "One person",
                "models": {"gru": {"label": "One person", "confidence": 0.9}},
            }
        )
    )
    monkeypatch.setenv("REACHY_MINI_NEURAL_STATUS", str(status))
    monkeypatch.setenv("REACHY_MINI_ATTENTION_POLICY", "hybrid")
    monkeypatch.setenv("REACHY_MINI_PREVIEW_MODE", "mjpeg")
    monkeypatch.setattr("reachy_mini_conversation_app.face_preview.ThreadingHTTPServer", LocalTestServer)
    preview = FacePreview()
    monkeypatch.setattr(preview._doa_hint, "start", lambda: None)
    preview.start()
    assert preview._server is not None
    conn = HTTPConnection(*preview._server.server_address, timeout=2)
    try:
        conn.request("GET", "/api/neural-attention")
        response = conn.getresponse()
        assert response.status == 200
        body = _json.loads(response.read())
        assert body["policy_mode"]["effective"] == "rule" and body["policy_mode"]["requested"] == "hybrid"
        assert body["learned_controls_motion"] is False and body["shadow"]["models"]["gru"]["label"] == "One person"
        conn.request("GET", "/")
        page = conn.getresponse().read().decode("utf-8")
        assert 'id="neuralAttention"' in page and 'id="badGazeDesired"' in page
    finally:
        conn.close()
        preview.stop()
