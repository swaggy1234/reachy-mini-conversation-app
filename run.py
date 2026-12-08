"""Launch the checkout with managed dependencies and persistent local storage."""

import os
import sys
import shutil
import sqlite3
import argparse
import subprocess
from typing import Any
from pathlib import Path


def main() -> None:
    """Prepare the environment, optionally restore memory, and start Reachy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="Wireless robot hostname or IP; omit for SDK auto-detection")
    parser.add_argument("--restore-memory", action="store_true", help="Import the included personal data on first use")
    parser.add_argument("--voice", action="store_true", help="Install optional voice identity models")
    parser.add_argument("--stationary", action="store_true", help="Run SDK media and feedback without motor commands")
    parser.add_argument("--no-startup-motion", action="store_true", help="Skip wake and settling; start with gaze Off")
    parser.add_argument("--prepared", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    arm_marker = os.getenv("REACHY_MINI_SUPERVISED_VOICE_ARM_MARKER")
    if arm_marker and (
        not args.host
        or args.stationary
        or os.getenv("REACHY_MINI_SUPERVISED_SHADOW") == "1"
        or os.getenv("REACHY_MINI_SUPERVISED_SMOKE_MARKER")
        or not Path(arm_marker).is_absolute()
        or os.path.lexists(arm_marker)
        or os.getenv("REACHY_MINI_BROWSER_ONLY_VIDEO", "0").strip().lower() not in {"0", "off", "no", "false", ""}
    ):
        parser.error(
            "Supervised Follow Voice requires an explicit SDK host, a fresh absolute arm-marker path, and no stationary, shadow, browser-only or smoke-test launch lock"
        )
    if args.stationary and not args.host:
        parser.error("--stationary requires an explicit robot host")
    if args.no_startup_motion and (not args.host or arm_marker or os.getenv("REACHY_MINI_SUPERVISED_SMOKE_MARKER")):
        parser.error("--no-startup-motion requires an explicit robot host and no supervised motion trial")
    root = Path(__file__).resolve().parent
    if not args.prepared:
        uv = shutil.which("uv")
        if uv is None:
            parser.exit(1, "Install uv first: python -m pip install uv\nThen run this command again.\n")
        result = subprocess.run(
            [
                uv,
                "run",
                "--locked",
                "--no-dev",
                "--python",
                "3.12",
                *(["--extra", "voice"] if args.voice else []),
                "python",
                str(root / "run.py"),
                "--prepared",
                *sys.argv[1:],
            ],
            cwd=root,
            check=False,
        )
        raise SystemExit(result.returncode)

    instance = root / "cache" / "reachy-instance"
    instance.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination = instance / "guest_profiles.sqlite3"
    if args.restore_memory:
        if destination.exists():
            parser.exit(1, "Existing memory was left unchanged. Run without --restore-memory to use it.\n")
        source = root / "data" / "guest_profiles.sqlite3"
        if not source.is_file():
            parser.exit(1, "The included memory snapshot is missing.\n")
        with sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True) as saved:
            if saved.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                parser.exit(1, "The memory snapshot failed its integrity check.\n")
            with sqlite3.connect(destination) as restored:
                saved.backup(restored)
        destination.chmod(0o600)

    from reachy_mini import ReachyMini
    from reachy_mini_conversation_app.main import run

    settings = argparse.Namespace(
        command=None,
        ui=True,
        no_camera=False,
        debug=False,
        robot_name=None,
        voice_identification=args.voice,
        stationary=args.stationary,
        no_startup_motion=args.no_startup_motion,
        supervised_voice_arm_marker=arm_marker,
    )
    if args.host:
        # Wireless robots always stream camera over WebRTC from the daemon — never a local Mac webcam.
        # Preview page at :8765 connects to the same robot signalling host for native H.264 video.
        import time

        os.environ["REACHY_MINI_CAMERA_HOST"] = args.host
        # SDK MediaManager defaults signalling_host to daemon_status.wlan_ip, which can be
        # the robot SoftAP address (e.g. 10.42.0.1) unreachable from the LAN. Force the
        # same host the user passed for HTTP control so WebRTC signalling works on Wi‑Fi.
        from reachy_mini.media.media_manager import MediaManager

        _media_init = MediaManager.__init__

        def _media_init_lan(self, *media_args, **media_kwargs):  # type: ignore[no-untyped-def]
            media_kwargs["signalling_host"] = args.host
            return _media_init(self, *media_args, **media_kwargs)

        MediaManager.__init__ = _media_init_lan  # type: ignore[method-assign]
        # Pick the media owner and its matching preview before opening a peer.
        browser_only = os.environ.get("REACHY_MINI_BROWSER_ONLY_VIDEO", "0").strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        media_backend = "no_media" if browser_only else "webrtc"
        os.environ["REACHY_MINI_VISION_SOURCE"] = "browser" if browser_only else "sdk"
        os.environ["REACHY_MINI_PREVIEW_MODE"] = "h264" if browser_only else "mjpeg"
        if browser_only:
            os.environ.setdefault("REACHY_MINI_FACE_BACKEND", "insightface")
            os.environ.setdefault("REACHY_MINI_FACE_DETECTOR", "yolo")
            os.environ.setdefault("REACHY_MINI_HEAD_TRACKING", "0")
            print(
                "Browser-only video: smooth H.264 at :8765 feeds YOLO/InsightFace; "
                "SDK WebRTC media disabled (no second encoder). "
                "Set REACHY_MINI_BROWSER_ONLY_VIDEO=0 for robot audio.",
                flush=True,
            )

        # Signalling WS to :8443 is occasionally slow right after a prior client disconnects.
        class NoStartupMotionReachyMini(ReachyMini):
            def __init__(self, **kwargs: Any) -> None:
                self._initializing = True
                super().__init__(**kwargs)
                self._initializing = False

            def set_automatic_body_yaw(self, enabled: bool) -> None:
                """Skip the SDK constructor's usual kinematics configuration write."""
                if not self._initializing and not args.stationary:
                    super().set_automatic_body_yaw(enabled)

        robot_type = (
            NoStartupMotionReachyMini if args.stationary or args.no_startup_motion or arm_marker else ReachyMini
        )
        robot = None
        last_error: BaseException | None = None
        for attempt in range(1, 6):
            try:
                robot = robot_type(
                    connection_mode="network",
                    host=args.host,
                    media_backend=media_backend,
                )
                break
            except (TimeoutError, OSError, KeyError, ConnectionError) as exc:
                last_error = exc
                print(f"Robot connect attempt {attempt}/5 failed: {exc}", flush=True)
                time.sleep(2.0 * attempt)
        if robot is None:
            raise SystemExit(f"Could not connect to Reachy Mini on {args.host}: {last_error}")
        if browser_only:
            # SDK no_media releases the daemon camera/encoder. Re-acquire so the
            # browser can be the sole WebRTC consumer on :8443 (Test A path).
            try:
                import urllib.request

                req = urllib.request.Request(
                    f"http://{args.host}:8000/api/media/acquire",
                    method="POST",
                    data=b"",
                )
                with urllib.request.urlopen(req, timeout=8) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
                print(f"Daemon media re-acquired for browser H.264 ({body.strip()})", flush=True)
            except Exception as exc:
                print(f"WARNING: could not re-acquire daemon media: {exc}", flush=True)
            # look_at_image() needs camera K/D/resolution even without an SDK video peer.
            try:
                from reachy_mini_conversation_app.calibration_camera import (
                    install_calibration_only_camera,
                )

                install_calibration_only_camera(robot)
                print("Installed calibration-only camera for head aim / face bearing.", flush=True)
            except Exception as exc:
                print(f"WARNING: calibration camera stub failed: {exc}", flush=True)
        run(settings, robot=robot, instance_path=str(instance))
    else:
        run(settings, instance_path=str(instance))


if __name__ == "__main__":
    main()
