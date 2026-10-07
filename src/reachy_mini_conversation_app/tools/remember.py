import logging
from typing import Any

from reachy_mini_conversation_app.memory import add_memory_fact
from reachy_mini_conversation_app.identity import IdentityStoreError
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class Remember(Tool):
    """Save one short long-term memory fact about the user."""

    name = "remember"
    description = (
        "Save ONE useful fact or dated plan for the currently identified person, available when their face returns. "
        "Use this for stable user information they explicitly shared: name, preferences, hobbies, recurring projects, "
        "important people, or plans. Keep each fact atomic and under one sentence. Do not save sensitive data "
        "(passwords, addresses, payment info, health diagnoses) or fleeting details. Use this silently in the "
        'background; acknowledge naturally without saying "I will remember that".'
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "fact": {
                "type": "string",
                "description": (
                    "A short, third-person statement about the user, such as "
                    '"Has a dog named Mochi" or "Prefers replies in French". One fact per call.'
                ),
            },
        },
        "required": ["fact"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Save one memory fact."""
        fact = kwargs.get("fact")
        if not isinstance(fact, str) or not fact.strip():
            logger.warning("remember: empty fact")
            return {"error": "fact must be a non-empty string"}

        try:
            if deps.people is not None:
                await deps.people.wait_for_speaker(kwargs.get("_memory_turn"))
            stored = (
                deps.people.remember_fact(fact, turn_id=kwargs.get("_memory_turn"))
                if deps.people is not None
                else add_memory_fact(deps.instance_path, fact)
            )
        except IdentityStoreError as exc:
            return {"error": str(exc)}
        if stored is None:
            return {"error": "fact was empty or invalid; nothing was saved"}

        logger.info("Tool call: remember fact=%s", stored.text[:120])
        return {"saved": stored.text, "memory_id": stored.id}
