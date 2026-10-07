"""Explicitly enroll a local face and voice profile."""

import asyncio
import logging
from typing import Any

from reachy_mini_conversation_app.identity import IdentityStoreError
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class RememberGuest(Tool):
    """Save an opted-in guest profile on the Reachy Mini."""

    name = "remember_guest"
    description = (
        "Save a guest's face and voice locally for returning-guest recognition. Call only after the person "
        "has said exactly 'I consent to save my face and voice as <name>.' Enrollment works only when exactly "
        "one face is visible and a usable voice sample was captured. This is personalization, never authentication."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The name the guest used in the exact spoken consent phrase.",
            },
        },
        "required": ["name"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Enroll one person after the perception service validates spoken consent."""
        name = kwargs.get("name")
        if not isinstance(name, str) or not name.strip():
            return {"error": "name must be a non-empty string"}
        if deps.people is None:
            return {"error": "local guest recognition is not running"}
        try:
            saved_name = await asyncio.to_thread(deps.people.enroll_current_person, name)
        except IdentityStoreError as exc:
            logger.warning("Guest enrollment was not completed: %s", exc)
            return {"error": str(exc)}
        logger.info("Saved local guest identity profile for %s", saved_name)
        return {"saved": "local face and voice profile", "name": saved_name}
