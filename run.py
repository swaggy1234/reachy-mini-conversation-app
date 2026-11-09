"""Launch the checkout with managed dependencies and persistent local storage."""

import sys
import shutil
import sqlite3
import argparse
import subprocess
from pathlib import Path


def main() -> None:
    """Prepare the environment, optionally restore memory, and start Reachy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="Wireless robot hostname or IP; omit for SDK auto-detection")
    parser.add_argument("--restore-memory", action="store_true", help="Import the included personal data on first use")
    parser.add_argument("--voice", action="store_true", help="Install optional voice identity models")
    parser.add_argument("--prepared", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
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
        command=None, ui=True, no_camera=False, debug=False, robot_name=None, voice_identification=args.voice
    )
    if args.host:
        # Wireless robots always stream camera over WebRTC from the daemon — never a local Mac webcam.
        # Preview page at :8765 connects to the same robot signalling host for native H.264 video.
        import os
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
        # Signalling WS to :8443 is occasionally slow right after a prior client disconnects.
        robot = None
        last_error: BaseException | None = None
        for attempt in range(1, 6):
            try:
                robot = ReachyMini(connection_mode="network", host=args.host, media_backend="webrtc")
                break
            except (TimeoutError, OSError, KeyError, ConnectionError) as exc:
                last_error = exc
                print(f"WebRTC connect attempt {attempt}/5 failed: {exc}", flush=True)
                time.sleep(2.0 * attempt)
        if robot is None:
            raise SystemExit(f"Could not connect to Reachy Mini WebRTC on {args.host}: {last_error}")
        run(settings, robot=robot, instance_path=str(instance))
    else:
        run(settings, instance_path=str(instance))


if __name__ == "__main__":
    main()
