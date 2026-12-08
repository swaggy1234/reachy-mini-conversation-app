"""Compatibility shim — canonical module is ``simulation.crowd_sim``.

Old import paths keep working and resolve to the same module object::

    import reachy_mini_conversation_app.multiparty_crowd_sim as m
    import reachy_mini_conversation_app.simulation.crowd_sim as n
    assert m is n
"""

from __future__ import annotations
import sys

from reachy_mini_conversation_app.simulation import crowd_sim as _canonical


sys.modules[__name__] = _canonical
