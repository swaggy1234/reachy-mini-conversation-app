#!/usr/bin/env python3
"""Face Insight agent for the companion Mac (operator 2026-12-08).

Reachy Mini Control starts apps on the robot. When it starts the inert Face Insight launcher
(``reachy_mini_multi_face_detection``), this agent starts the full application on this Mac, then the read-only
neural shadow once the new policy log appears. When Control stops the launcher, the agent stops both: SIGINT
first (the app's own clean shutdown), then SIGTERM, then SIGKILL, each to the whole process group.

It only starts and stops processes; it never talks to the motors. Standard library only. Configuration:
``~/.config/face-insight/agent.json`` (see ``agent.example.json``). Run by launchd (``install_agent.sh``).
"""

from __future__ import annotations
import os
import sys
import json
import time
import signal
import logging
import subprocess
import urllib.request
from pathlib import Path


CONFIG = Path(os.environ.get("FACE_INSIGHT_AGENT_CONFIG", Path.home() / ".config" / "face-insight" / "agent.json"))
log = logging.getLogger("face_insight_agent")


def load_config() -> dict:
    """Read the agent configuration and fill in defaults."""
    cfg = json.loads(CONFIG.read_text())
    cfg.setdefault("app_name", "reachy_mini_multi_face_detection")
    cfg.setdefault("poll_s", 1.0)
    cfg.setdefault("unreachable_stop_s", 60.0)
    cfg.setdefault("policy_log_dir", str(Path.home() / "reachy_policy_logs"))
    return cfg


def launcher_state(host: str, name: str) -> str | None:
    """Return "starting"/"running" while the launcher holds the app slot, "" otherwise, None if unreachable."""
    try:
        with urllib.request.urlopen(f"http://{host}:8000/api/apps/current-app-status", timeout=2) as res:
            status = json.loads(res.read() or b"null")
    except (OSError, ValueError):
        return None
    if status and (status.get("info") or {}).get("name") == name and status.get("state") in {"starting", "running"}:
        return str(status["state"])
    return ""


def app_running(host: str, name: str) -> bool | None:
    """True/False from the daemon; None when the daemon cannot be reached."""
    state = launcher_state(host, name)
    return None if state is None else bool(state)


def media_available(host: str) -> bool | None:
    """Whether the daemon is serving camera/audio (WebRTC) to network clients; None if unknown."""
    try:
        with urllib.request.urlopen(f"http://{host}:8000/api/media/status", timeout=2) as res:
            return bool(json.loads(res.read() or b"{}").get("available"))
    except (OSError, ValueError):
        return None


def ensure_media(host: str, timeout_s: float = 15.0) -> bool:
    """Take the camera/audio back for the Mac's WebRTC stream.

    The launcher is a ``no_media`` app, and the daemon releases its media server when such an app starts, which
    also stops the WebRTC stream the full app reads (live 2026-12-08 18:36: no camera until media was
    re-acquired). Re-acquiring touches no motor.
    """
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if media_available(host):
            return True
        try:
            req = urllib.request.Request(f"http://{host}:8000/api/media/acquire", method="POST", data=b"")
            with urllib.request.urlopen(req, timeout=10):
                pass
        except OSError as exc:
            log.warning("media acquire failed: %s", exc)
        time.sleep(1.0)
    return bool(media_available(host))


class Child:
    """One process group started by the agent."""

    def __init__(self, label: str, argv: list[str], cwd: str, env: dict, logfile: Path) -> None:
        """Start ``argv`` in its own session (process group), logging to ``logfile``."""
        self.label = label
        logfile.parent.mkdir(parents=True, exist_ok=True)
        self.out = logfile.open("ab")
        self.proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdout=self.out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        log.info("started %s (pid %d): %s", label, self.proc.pid, " ".join(argv))

    def alive(self) -> bool:
        """Return whether the group leader is still running."""
        return self.proc.poll() is None

    def group_alive(self) -> bool:
        """Return whether any process of the group remains (the leader may exit before its children)."""
        try:
            os.killpg(self.proc.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def stop(self) -> None:
        """SIGINT (clean shutdown), then SIGTERM, then SIGKILL, until no process of the group is left."""
        for sig, wait_s in ((signal.SIGINT, 20.0), (signal.SIGTERM, 8.0), (signal.SIGKILL, 3.0)):
            if not self.group_alive():
                break
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                break
            end = time.time() + wait_s
            while time.time() < end:
                self.proc.poll()  # Reap the leader so a zombie does not keep the group alive.
                if not self.group_alive():
                    break
                time.sleep(0.1)
            else:
                log.warning("%s still running after %s", self.label, sig.name)
        self.proc.poll()
        log.info("stopped %s (exit %s)", self.label, self.proc.returncode)
        self.out.close()


def newest_log(directory: str, after: float) -> Path | None:
    """Return the newest policy log created since ``after``, if any."""
    logs = sorted(Path(directory).glob("policy-*.jsonl"), key=lambda p: p.stat().st_mtime)
    fresh = [p for p in logs if p.stat().st_ctime >= after - 1]
    return fresh[-1] if fresh else None


def main() -> None:
    """Watch the daemon and start or stop the app with the robot launcher."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    host, name = cfg["robot_host"], cfg["app_name"]
    logs = Path(cfg.get("log_dir", Path.home() / "Library" / "Logs" / "FaceInsight"))
    env = {**os.environ, **cfg.get("env", {})}
    app: Child | None = None
    shadow: Child | None = None
    started_at = 0.0
    unreachable_since: float | None = None
    stopping = False

    def shutdown(*_: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    log.info("watching %s for app %s", host, name)
    while not stopping:
        launcher = launcher_state(host, name)
        state = None if launcher is None else bool(launcher)
        now = time.time()
        if state is None:
            unreachable_since = unreachable_since or now
        else:
            unreachable_since = None
        want = state is True or (
            state is None and app is not None and now - unreachable_since < cfg["unreachable_stop_s"]
        )
        if want and app is None and launcher == "running":
            # Start only once the launcher has finished starting (and so released media), then take media back.
            if not ensure_media(host):
                log.warning("robot camera/audio not available; starting the app anyway (it retries the camera)")
            app = Child("face-insight app", cfg["app_command"], cfg["workdir"], env, logs / "app.log")
            started_at = now
        if app is not None and want and shadow is None and cfg.get("shadow_command"):
            fresh = newest_log(cfg["policy_log_dir"], started_at)
            if fresh is not None:
                shadow = Child(
                    "neural shadow",
                    [*cfg["shadow_command"], "--file", str(fresh)],
                    cfg["workdir"],
                    env,
                    logs / "shadow.log",
                )
        if app is not None and want and launcher == "running" and media_available(host) is False:
            log.info("robot media released while the app runs; re-acquiring")
            ensure_media(host)
        if app is not None and not app.alive() and want:
            log.warning(
                "app exited on its own (exit %s); press Stop then Start in Reachy Mini Control to restart",
                app.proc.poll(),
            )
        if app is not None and not want:
            log.info("launcher stopped%s; stopping the app", " (robot unreachable)" if state is None else "")
            for child in (shadow, app):
                if child is not None:
                    child.stop()
            app = shadow = None
        time.sleep(cfg["poll_s"])
    for child in (shadow, app):
        if child is not None:
            child.stop()


if __name__ == "__main__":
    sys.exit(main())
