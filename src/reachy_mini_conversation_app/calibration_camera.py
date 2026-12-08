"""Intrinsics-only camera stub for browser-only / no_media head aiming."""

from __future__ import annotations
from typing import Any


def install_calibration_only_camera(robot: Any) -> None:
    """Attach wireless-cam K/D at 1280x720 so ``look_at_image`` works without SDK video.

    Browser-only mode has no live SDK camera peer; YOLO still sees faces from the
    H.264 tab, but head aim and face bearings need ``media.camera.resolution`` /
    ``.K`` / ``.D``. This stub is calibration only — not a second video consumer.
    """
    import numpy as np

    from reachy_mini.media.camera_utils import scale_intrinsics
    from reachy_mini.media.camera_constants import CameraResolution, ReachyMiniWirelessCamSpecs

    class _CalibrationOnlyCamera:
        """Intrinsics-only stub. Browser H.264 owns the live frames."""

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
            return None

        def get_frame(self) -> None:
            return None

        def read_jpeg(self) -> None:
            return None

    media = getattr(robot, "media", None) or getattr(robot, "media_manager", None)
    if media is None:
        raise RuntimeError("robot media manager missing")
    media.camera = _CalibrationOnlyCamera()
