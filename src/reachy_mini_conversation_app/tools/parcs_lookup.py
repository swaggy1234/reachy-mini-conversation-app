"""Ground PARCS Lab answers in the local reviewed source corpus."""

import time
from typing import Any

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


class PARCSLookup(Tool):
    """Return cited context for the active host's current question."""

    name = "parcs_lookup"
    description = "Look up official PARCS Lab research, team, news, or paper evidence before answering."
    parameters_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Specific question with relevant prior topic"},
            "start_visit": {
                "type": "boolean",
                "description": "Open a tour only when the visitor asked about the lab or requested a visit",
            },
        },
        "required": ["query"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, object]:
        """Retrieve local context without a second conversation or network request."""
        query = kwargs.get("query")
        if deps.parcs_host is None or not isinstance(query, str) or not query.strip():
            return {"status": "host_inactive_or_empty_query"}
        return deps.parcs_host.retrieve(query[:500], time.monotonic(), start_visit=kwargs.get("start_visit") is True)
