"""Choose a conversational gaze audience without bypassing motion limits."""

from typing import Any

from reachy_mini_conversation_app.identity import IdentityStoreError
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


class AddressPeople(Tool):
    """Direct a response to one person or the visible group."""

    name = "address_people"
    description = (
        "Choose who to look at while speaking: 'group' for a slow sweep across all visible faces, "
        "'speaker' for the current speaker, or a recognized visible person's exact name. "
        "Use group when explaining or presenting to everyone. A new human speech turn interrupts group gaze."
    )
    parameters_schema = {
        "type": "object",
        "properties": {"audience": {"type": "string", "description": "group, speaker, or an exact visible name"}},
        "required": ["audience"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Update the gaze audience in the shared perception controller."""
        audience = kwargs.get("audience")
        if not isinstance(audience, str) or not audience.strip() or deps.people is None:
            return {"error": "A visible audience and an active people tracker are required."}
        try:
            return {"audience": deps.people.address_people(audience.strip())}
        except IdentityStoreError as exc:
            return {"error": str(exc)}
