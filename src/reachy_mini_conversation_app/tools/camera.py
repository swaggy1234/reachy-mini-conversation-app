import base64
import logging
from typing import Any, Dict

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class Camera(Tool):
    """Take a picture with the camera to see what is in front of the robot."""

    name = "camera"
    description = (
        "Take a picture with the camera to see what is in front of the robot. "
        "Use this when the user asks you to look at something, see what they are holding, "
        "check their appearance, describe the scene, or comment on how they look. "
        "Also use it when the user asks what you can see or wants your visual opinion. "
        "The result includes people_visible, the number of faces the tracker currently sees. "
        "When asked how many people are there, answer with people_visible. "
        "The camera is live, each call captures the current moment. "
        "If the user asks you to look without saying at what, do not ask for clarification, call this tool and describe what you see. "
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": (
                    "What to observe or ask about in the picture. "
                    "Examples: what is the user holding, describe the user's outfit, "
                    "what do you see around you, how does the user look today."
                ),
            },
        },
        "required": ["question"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Take a picture with the camera and return the base64-encoded JPEG."""
        question = (kwargs.get("question") or "").strip()
        if not question:
            logger.warning("camera: empty question")
            return {"error": "question must be a non-empty string"}

        logger.info("Tool call: camera question=%s", question[:120])

        people_visible = _people_visible(deps.people)

        if not deps.camera_enabled:
            if people_visible:
                return {"people_visible": people_visible}
            logger.error("Camera is disabled")
            return {"error": "Camera is disabled"}

        # Browser-only mode: SDK has no live camera; use the latest H.264 /vision_frame JPEG.
        jpeg_bytes = _browser_preview_jpeg(deps.people)
        if not jpeg_bytes:
            try:
                jpeg_bytes = deps.reachy_mini.media.get_frame_jpeg()
            except Exception:
                jpeg_bytes = None
        if not jpeg_bytes:
            try:
                jpeg_bytes = _encode_jpeg(deps.reachy_mini.media.get_frame())
            except Exception:
                jpeg_bytes = None
        if not jpeg_bytes:
            if people_visible:
                logger.info("Camera still unavailable; reporting people_visible=%s", people_visible)
                return {"people_visible": people_visible}
            logger.error("No frame available from camera")
            return {"error": "No frame available"}

        result: dict[str, Any] = {"b64_im": base64.b64encode(jpeg_bytes).decode("utf-8")}
        if people_visible is not None:
            result["people_visible"] = people_visible
        return result


def _people_visible(people: Any) -> int | None:
    """Return how many tracks are visible, or None when no tracker is running."""
    if people is None:
        return None
    try:
        tracks = people.tracks()
    except AttributeError:
        return None
    return sum(1 for track in tracks if bool(track.visible))


def _browser_preview_jpeg(people: Any) -> bytes | None:
    """Latest JPEG from the H.264 preview buffer (browser /vision_frame path)."""
    if people is None:
        return None
    preview = getattr(people, "_preview", None)
    if preview is None or not hasattr(preview, "jpeg_snapshot"):
        return None
    try:
        data = preview.jpeg_snapshot(annotated=False)
    except Exception:
        return None
    return data or None


def _encode_jpeg(frame: object) -> bytes | None:
    """Encode a BGR frame when the SDK JPEG grab returns nothing."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    if not isinstance(frame, np.ndarray):
        return None
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        return None
    return encoded.tobytes()
