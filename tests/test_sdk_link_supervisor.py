"""SDK WebSocket link supervision: reconnect the data link only."""

import threading
from types import SimpleNamespace

import websockets.sync.client as ws_sync

from reachy_mini_conversation_app.robot_feedback import SdkLinkSupervisor


def _fake_client(recv_alive: bool):
    client = SimpleNamespace(
        host="192.168.1.141",
        port=8000,
        _stop_event=threading.Event(),
        _ws=None,
        _is_alive=False,
        dispatched=[],
    )
    stop_recv = threading.Event()
    client._recv_loop = lambda: stop_recv.wait(5)
    client._dispatch = client.dispatched.append
    thread = threading.Thread(target=stop_recv.wait, args=(5 if recv_alive else 0,), daemon=True)
    thread.start()
    if not recv_alive:
        thread.join()
    client._recv_thread = thread
    return client, stop_recv


def test_closed_socket_is_reconnected_and_dispatch_hook_kept(monkeypatch):
    """A closed socket is reconnected and the dispatch hook is kept."""
    client, stop_recv = _fake_client(recv_alive=False)
    connects = []
    monkeypatch.setattr(
        ws_sync, "connect", lambda uri, **kw: connects.append((uri, kw)) or SimpleNamespace(close=lambda: None)
    )
    supervisor = SdkLinkSupervisor(client)
    client._dispatch("message")  # The supervisor's wrapper still forwards to the original handler.
    assert client.dispatched == ["message"]
    assert supervisor.check(supervisor._last_message + 0.1)
    assert connects[0][0] == "ws://192.168.1.141:8000/ws/sdk" and connects[0][1]["compression"] == "deflate"
    assert client._recv_thread.is_alive() and client._is_alive
    stop_recv.set()


def test_live_stream_is_left_alone_and_deliberate_disconnect_is_respected(monkeypatch):
    """A live stream is left alone and a deliberate disconnect is respected."""
    client, stop_recv = _fake_client(recv_alive=True)
    monkeypatch.setattr(ws_sync, "connect", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no reconnect")))
    supervisor = SdkLinkSupervisor(client)
    client._dispatch("m")
    assert not supervisor.check(supervisor._last_message + 1.0)
    client._stop_event.set()
    assert not supervisor.check(supervisor._last_message + 60.0)
    stop_recv.set()


def test_silent_stream_is_replaced_and_failures_are_rate_limited(monkeypatch):
    """A silent stream is replaced and reconnect failures are rate-limited."""
    client, stop_recv = _fake_client(recv_alive=True)
    closed = []
    client._ws = SimpleNamespace(close=lambda: (closed.append(True), stop_recv.set()))
    attempts = []

    def fail(*_a, **_k):
        attempts.append(1)
        raise OSError("unreachable")

    monkeypatch.setattr(ws_sync, "connect", fail)
    supervisor = SdkLinkSupervisor(client)
    start = supervisor._last_message
    assert not supervisor.check(start + 6.0) and closed and len(attempts) == 1
    assert not supervisor.check(start + 6.5) and len(attempts) == 1  # Retry no faster than every 2 s.
    assert not supervisor.check(start + 8.1) and len(attempts) == 2
