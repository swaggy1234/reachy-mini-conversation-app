"""Modular identity subsystem for Reachy Mini.

Public compatibility surface (former ``identity.py`` module):
- LocalIdentityStore, FaceMatch, IdentityStoreError

New focused modules (import from submodules for new code):
- types, config, matcher, registry, gallery, learning, confirmation, manager, repository
"""

from reachy_mini_conversation_app.identity.types import IdentityState
from reachy_mini_conversation_app.identity.config import RecognitionThresholds
from reachy_mini_conversation_app.identity.manager import IdentityManager
from reachy_mini_conversation_app.identity.registry import IdentityRegistry
from reachy_mini_conversation_app.identity.repository import (
    FaceMatch,
    IdentityStoreError,
    LocalIdentityStore,
    _normalise_embedding,
)


__all__ = [
    "FaceMatch",
    "IdentityStoreError",
    "LocalIdentityStore",
    "IdentityManager",
    "IdentityRegistry",
    "IdentityState",
    "RecognitionThresholds",
    "_normalise_embedding",
]
