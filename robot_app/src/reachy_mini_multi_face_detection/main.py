"""Face Insight launcher: the robot-side half of the PARCS social-gaze host (operator 2026-12-08).

Reachy Mini Wireless runs Control-started apps on the robot itself, but Face Insight needs a companion Mac
(YOLO + InsightFace + cloud speech). This app is deliberately inert: it never commands a motor and never opens
the camera or microphone (``no_media``). Its only jobs are to occupy the app slot while it runs, which is the
signal the Mac's Face Insight agent watches to start and stop the full app, and to serve the panel page that
opens the Mac's Face Insight dashboard. MovementManager on the Mac remains the only motor writer.
"""

from __future__ import annotations
import threading

from reachy_mini import ReachyMini, ReachyMiniApp


class FaceInsightLauncher(ReachyMiniApp):
    """Inert launcher; the companion Mac runs perception, conversation and gaze."""

    custom_app_url: str | None = "http://0.0.0.0:8043"
    request_media_backend: str | None = "no_media"

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
        """Hold the app slot until Control presses Stop. No motion, no media."""
        self.logger.info("Face Insight launcher running; the companion Mac starts the full app")
        stop_event.wait()
        self.logger.info("Face Insight launcher stopping; the companion Mac stops the full app")


if __name__ == "__main__":
    # The daemon starts apps as `python -m <package>.main`; without this block the module only defines the
    # class and exits 0 at once (Control then shows the app as finished).
    app = FaceInsightLauncher()
    try:
        app.wrapped_run()
    except KeyboardInterrupt:
        app.stop()
