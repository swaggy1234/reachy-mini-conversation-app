"""Launch the checkout with managed dependencies and persistent local storage."""

import sys
import shutil
import sqlite3
import argparse
import subprocess
from pathlib import Path
from typing import Any


def _install_calibration_only_camera(robot: Any) -> None:
    """Attach wireless cam K/D at 1280x720 so look_at_image works with no_media.

    Browser-only mode has no SDK WebRTC camera object; YOLO still detects faces, but
    head aiming and face bearings call robot.look_at_image(), which requires
    media.camera.resolution / .K / .D. This stub provides calibration only — no
    second video consumer.
    """
    import numpy as np
    from reachy_mini.media.camera_constants import CameraResolution, ReachyMiniWirelessCamSpecs
    from reachy_mini.media.camera_utils import scale_intrinsics

    class _CalibrationOnlyCamera:
        """Intrinsics-only stub. Not a live capture source (browser H.264 owns frames)."""

        calibration_only = True

        def __init__(self) -> None:
            self.camera_specs = ReachyMiniWirelessCamSpecs()
            resolution = CameraResolution.R1280x720at30fps
            self._resolution = (int(resolution.value[0]), int(resolution.value[1]))
            original_size = (
                CameraResolution.R3840x2592at30fps.value[0],
                CameraResolution.R3840x2592at30fps.value[1],
            )
            self.resized_K = scale_intrinsics(
                np.asarray(self.camera_specs.K, dtype=np.float64),
                original_size,
                self._resolution,
                float(resolution.value[3]),
            )

        @property
        def resolution(self) -> tuple[int, int]:
            return self._resolution

        @property
        def K(self) -> Any:
            return self.resized_K

        @property
        def D(self) -> Any:
            return np.asarray(self.camera_specs.D, dtype=np.float64)

        def read(self) -> None:
            """SDK get_frame() may call this; browser-only mode has no pixels here."""
            return None

        def get_frame(self) -> None:
            return None

        def read_jpeg(self) -> None:
            """LLM camera tool / get_frame_jpeg — pixels come from browser /vision_frame."""
            return None

    cam = _CalibrationOnlyCamera()
    media = getattr(robot, "media", None) or getattr(robot, "media_manager", None)
    if media is None:
        raise RuntimeError("robot media manager missing")
    media.camera = cam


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
        # Browser-only video (default): the :8765 H.264 page is the sole WebRTC
        # consumer — same smooth path as the camera benchmarks. SDK webrtc would
        # open a second peer and the robot dual-encodes, which freezes the stream.
        # Tradeoff: robot mic/speaker WebRTC audio is unavailable in this mode;
        # motors + head tracking still work. Set REACHY_MINI_BROWSER_ONLY_VIDEO=0
        # to restore SDK media (choppier camera, full conversation audio).
        browser_only = os.environ.get("REACHY_MINI_BROWSER_ONLY_VIDEO", "1").strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        media_backend = "no_media" if browser_only else "webrtc"
        if browser_only:
            os.environ.setdefault("REACHY_MINI_VISION_SOURCE", "browser")
            os.environ.setdefault("REACHY_MINI_PREVIEW_MODE", "h264")
            print(
                "Browser-only video: smooth H.264 at :8765 feeds YOLO/DeepFace; "
                "SDK WebRTC media disabled (no second encoder). "
                "Set REACHY_MINI_BROWSER_ONLY_VIDEO=0 for robot audio.",
                flush=True,
            )
        # Signalling WS to :8443 is occasionally slow right after a prior client disconnects.
        robot = None
        last_error: BaseException | None = None
        for attempt in range(1, 6):
            try:
                robot = ReachyMini(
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
                _install_calibration_only_camera(robot)
                print("Installed calibration-only camera for head aim / face bearing.", flush=True)
            except Exception as exc:
                print(f"WARNING: calibration camera stub failed: {exc}", flush=True)
        run(settings, robot=robot, instance_path=str(instance))
    else:
        run(settings, instance_path=str(instance))


if __name__ == "__main__":
    main()
