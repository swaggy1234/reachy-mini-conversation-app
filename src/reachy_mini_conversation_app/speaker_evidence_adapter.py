"""Compatibility shim — canonical module is ``attention.speaker_evidence_adapter``.

Old import paths keep working and resolve to the same module object::

    import reachy_mini_conversation_app.speaker_evidence_adapter as m
    import reachy_mini_conversation_app.attention.speaker_evidence_adapter as n
    assert m is n
"""

from __future__ import annotations

import sys

from reachy_mini_conversation_app.attention import speaker_evidence_adapter as _canonical

sys.modules[__name__] = _canonical
