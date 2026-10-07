"""Delete a locally stored face and voice profile."""

import logging
from typing import Any

from reachy_mini_conversation_app.identity import IdentityStoreError
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class ForgetGuest(Tool):
    """Remove one guest's local identity profile."""

    name = "forget_guest"
    description = (
        "Delete a guest's locally stored face and voice profile when asked. "
        "This removes the profile from the app instance and stops future local matching."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The guest name to remove.",
            },
        },
        "required": ["name"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Delete one local profile by name."""
        name = kwargs.get("name")
        if not isinstance(name, str) or not name.strip():
            return {"error": "name must be a non-empty string"}
        if deps.people is None:
            return {"error": "local guest recognition is not running"}
        try:
            removed = deps.people.forget_guest(name)
        except IdentityStoreError as exc:
            logger.warning("Guest profile deletion failed: %s", exc)
            return {"error": str(exc)}
        if not removed:
            return {"error": f'No local guest profile named "{name.strip()}" was found.'}
        logger.info("Deleted local guest identity profile for %s", name.strip())
        return {"removed": name.strip()}
