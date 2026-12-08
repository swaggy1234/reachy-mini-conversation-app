"""Run the launcher directly (development only)."""

from .app import FaceInsightLauncher

if __name__ == "__main__":
    FaceInsightLauncher().wrapped_run()
