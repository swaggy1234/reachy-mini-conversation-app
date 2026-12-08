"""Local Face Insight API for identity, attention, and operator controls."""

from __future__ import annotations
import json
import logging
from typing import Any, Callable
from http.server import BaseHTTPRequestHandler
from http.cookies import SimpleCookie
from urllib.parse import parse_qs, urlparse

from reachy_mini_conversation_app.identity import IdentityStoreError
from reachy_mini_conversation_app.identity_observability import get_observatory


logger = logging.getLogger(__name__)

_SESSION_COOKIE = "reachy_dash_session"
_JSON_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "X-Content-Type-Options": "nosniff",
}


class DashboardRouter:
    """Serve Face Insight API requests on the preview server."""

    def __init__(
        self,
        *,
        identity_store_provider: Callable[[], Any] | None = None,
        people_provider: Callable[[], Any] | None = None,
    ) -> None:
        """Store optional providers for the identity store and the current people list."""
        self._identity_store_provider = identity_store_provider
        self._people_provider = people_provider

    def handles(self, path: str) -> bool:
        """Return True for paths under ``/api/``."""
        return path.startswith("/api/")

    def handle(self, handler: BaseHTTPRequestHandler) -> None:
        """Serve one ``/api/`` request, rejecting non-localhost clients and bad Host headers."""
        parsed = urlparse(handler.path)
        path = parsed.path
        if not self._localhost_ok(handler):
            self._json(handler, 403, {"error": "localhost_only"})
            return
        if not self._host_ok(handler):
            self._json(handler, 403, {"error": "invalid_host"})
            return
        method = handler.command.upper()
        if method == "POST" and path == "/api/session/login":
            self._login(handler)
            return
        if method == "POST" and path == "/api/session/open":
            self._open_local_session(handler)
            return
        if method == "POST" and path == "/api/session/logout":
            self._logout(handler)
            return
        if method == "POST" and path == "/api/gaze-mode":
            expected_origin = "http://" + (handler.headers.get("Host") or "")
            if handler.headers.get("Origin") != expected_origin or not get_observatory().authorized(
                self._session(handler)
            ):
                self._json(handler, 403, {"error": "Open Face Insight locally to change gaze mode"})
                return
            try:
                length = int(handler.headers.get("Content-Length", "0"))
                if not 0 < length <= 256:
                    raise ValueError("Invalid body length")
                request = json.loads(handler.rfile.read(length))
                mode = request["mode"]
                offscreen = request.get("offscreen", False)
                if not isinstance(mode, str) or not isinstance(offscreen, bool):
                    raise TypeError("Invalid mode")
            except (ValueError, TypeError, KeyError):
                self._json(handler, 400, {"error": "Invalid gaze mode"})
                return
            people = self._people()
            result = (
                people.set_operator_gaze_mode(mode, offscreen=offscreen)
                if people is not None
                else {"ok": False, "error": "Gaze unavailable"}
            )
            self._json(handler, 200 if result.get("ok") else 400, result)
            return
        if method == "POST" and path == "/api/av-learning":
            if handler.headers.get("Origin") != "http://" + (
                handler.headers.get("Host") or ""
            ) or not get_observatory().authorized(self._session(handler)):
                self._json(handler, 403, {"error": "Open Face Insight locally"})
                return
            try:
                size = int(handler.headers.get("Content-Length", "0"))
                if not 0 < size <= 256:
                    raise ValueError
                payload = json.loads(handler.rfile.read(size))
                action = payload["action"]
                attempt_id = payload.get("attempt_id")
            except (ValueError, TypeError, KeyError):
                self._json(handler, 400, {"error": "Invalid learning request"})
                return
            people = self._people()
            ok = people is not None and people.control_av_learning(action, attempt_id)
            self._json(
                handler,
                200 if ok else 409,
                {"ok": ok, "error": None if ok else "Select Off or Shadow and choose an eligible attempt"},
            )
            return
        if method == "POST" and path == "/api/enroll":
            if not get_observatory().authorized(self._session(handler)):
                self._json(handler, 401, {"error": "unauthorized"})
                return
            self._enroll(handler)
            return
        if method == "POST" and path in {"/api/people/delete-sample", "/api/people/forget"}:
            if handler.headers.get("Origin") != "http://" + (
                handler.headers.get("Host") or ""
            ) or not get_observatory().authorized(self._session(handler)):
                self._json(handler, 403, {"error": "Open Face Insight locally to edit the gallery"})
                return
            self._edit_gallery(handler, path)
            return
        if method != "GET":
            handler.send_error(405)
            return
        if path == "/api/session/status":
            obs = get_observatory()
            self._json(handler, 200, {"authorized": obs.authorized(self._session(handler))})
            return
        if not get_observatory().authorized(self._session(handler)):
            self._json(handler, 401, {"error": "unauthorized"})
            return
        if path == "/api/gaze-mode":
            people = self._people()
            if people is None:
                self._json(handler, 503, {"error": "Gaze unavailable"})
                return
            self._json(handler, 200, people.operator_gaze_status())
            return
        if path == "/api/av-learning":
            people = self._people()
            self._json(handler, 200, people.av_learning_status() if people is not None else {"enabled": False})
            return
        if path == "/api/tracks":
            self._json(handler, 200, get_observatory().tracks_payload())
            return
        if path == "/api/identity-events":
            after = int((parse_qs(parsed.query).get("after") or ["0"])[0] or 0)
            self._json(handler, 200, {"events": get_observatory().events_since(after)})
            return
        if path == "/api/speaker-events":
            after = int((parse_qs(parsed.query).get("after") or ["0"])[0] or 0)
            self._json(handler, 200, {"events": get_observatory().speaker_events_since(after)})
            return
        if path == "/api/diagnostics":
            self._json(handler, 200, get_observatory().diagnostics())
            return
        if path == "/api/people":
            store = self._store()
            profiles = store.list_profile_summaries() if store is not None else []
            self._json(
                handler,
                200,
                {
                    "profiles": profiles,
                    "empty": len(profiles) == 0,
                    "note": "Visible faces do not create profiles. Enrollment requires an explicit name (dashboard or spoken intro).",
                },
            )
            return
        if path == "/api/people/samples":
            store = self._store()
            try:
                profile_id = int((parse_qs(parsed.query).get("profile_id") or [""])[0])
            except ValueError:
                self._json(handler, 400, {"error": "profile_id must be an integer"})
                return
            name = store.profile_name(profile_id) if store is not None else None
            if name is None:
                self._json(handler, 404, {"error": "No such profile"})
                return
            self._json(
                handler,
                200,
                {"profile_id": profile_id, "display_name": name, "samples": store.list_face_samples(profile_id)},
            )
            return
        if path == "/api/facts":
            store = self._store()
            facts = store.list_fact_summaries() if store is not None else []
            self._json(handler, 200, {"facts": facts, "empty": len(facts) == 0})
            return
        handler.send_error(404)

    def _store(self) -> Any:
        if self._identity_store_provider is None:
            return None
        return self._identity_store_provider()

    def _people(self) -> Any:
        if self._people_provider is None:
            return None
        return self._people_provider()

    def _enroll(self, handler: BaseHTTPRequestHandler) -> None:
        length = int(handler.headers.get("Content-Length", "0") or 0)
        raw = handler.rfile.read(min(length, 4096)) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._json(handler, 400, {"error": "invalid_json"})
            return
        try:
            track_id = int(payload.get("track_id"))
        except (TypeError, ValueError):
            self._json(handler, 400, {"error": "track_id must be an integer"})
            return
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            self._json(handler, 400, {"error": "name is required"})
            return
        people = self._people()
        if people is None or not hasattr(people, "name_track"):
            self._json(handler, 503, {"error": "people tracker unavailable"})
            return
        try:
            result = people.name_track(track_id, name)
        except IdentityStoreError as exc:
            self._json(handler, 409, {"error": str(exc)})
            return
        except Exception as exc:
            logger.exception("Dashboard enroll failed")
            self._json(handler, 500, {"error": str(exc)})
            return
        self._json(handler, 200, {"ok": True, **result})

    def _edit_gallery(self, handler: BaseHTTPRequestHandler, path: str) -> None:
        """Delete one face sample, or a whole person, from the local gallery."""
        store, people = self._store(), self._people()
        try:
            size = int(handler.headers.get("Content-Length", "0"))
            if not 0 < size <= 256:
                raise ValueError("Invalid body length")
            payload = json.loads(handler.rfile.read(size))
            key = "sample_id" if path.endswith("delete-sample") else "profile_id"
            target = int(payload[key])
        except (ValueError, TypeError, KeyError):
            self._json(handler, 400, {"error": "Invalid gallery request"})
            return
        if store is None:
            self._json(handler, 503, {"error": "Gallery unavailable"})
            return
        if key == "sample_id":
            removed = store.delete_face_sample(target)
            logger.info("Dashboard deleted face sample %s: %s", target, removed)
            self._json(handler, 200 if removed else 404, {"ok": removed})
            return
        name = store.profile_name(target)
        if name is None:
            self._json(handler, 404, {"error": "No such profile"})
            return
        removed = people.forget_guest(name) if people is not None else store.forget(name)
        logger.info("Dashboard forgot profile %s (%s): %s", target, name, removed)
        self._json(handler, 200 if removed else 404, {"ok": removed, "display_name": name})

    def _session(self, handler: BaseHTTPRequestHandler) -> str | None:
        raw = handler.headers.get("Cookie", "")
        cookie = SimpleCookie()
        try:
            cookie.load(raw)
        except Exception:
            return None
        morsel = cookie.get(_SESSION_COOKIE)
        return None if morsel is None else morsel.value

    def _localhost_ok(self, handler: BaseHTTPRequestHandler) -> bool:
        host = handler.client_address[0]
        return host in {"127.0.0.1", "::1", "localhost"}

    def _host_ok(self, handler: BaseHTTPRequestHandler) -> bool:
        host = (handler.headers.get("Host") or "").split(":")[0].strip().lower()
        return host in {"127.0.0.1", "localhost"}

    def _set_session_cookie(self, handler: BaseHTTPRequestHandler, session: str) -> None:
        handler.send_header(
            "Set-Cookie",
            f"{_SESSION_COOKIE}={session}; Path=/; HttpOnly; SameSite=Strict; Max-Age=86400",
        )

    def _open_local_session(self, handler: BaseHTTPRequestHandler) -> None:
        """Passwordless unlock for localhost (already gated by _localhost_ok / _host_ok)."""
        session = get_observatory().open_session()
        body = b'{"ok":true,"mode":"localhost_open"}'
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        self._set_session_cookie(handler, session)
        for key, value in _JSON_HEADERS.items():
            handler.send_header(key, value)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _login(self, handler: BaseHTTPRequestHandler) -> None:
        length = int(handler.headers.get("Content-Length", "0") or 0)
        raw = handler.rfile.read(min(length, 4096)) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._json(handler, 400, {"error": "invalid_json"})
            return
        token = str(payload.get("token") or "")
        session = get_observatory().login(token)
        if session is None:
            self._json(handler, 401, {"error": "invalid_token"})
            return
        body = json.dumps({"ok": True}).encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        self._set_session_cookie(handler, session)
        for key, value in _JSON_HEADERS.items():
            handler.send_header(key, value)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _logout(self, handler: BaseHTTPRequestHandler) -> None:
        get_observatory().logout(self._session(handler))
        body = b'{"ok":true}'
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header(
            "Set-Cookie",
            f"{_SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0",
        )
        for key, value in _JSON_HEADERS.items():
            handler.send_header(key, value)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _json(self, handler: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        for key, value in _JSON_HEADERS.items():
            handler.send_header(key, value)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
