"""Live transcript for the dashboard (operator request 2026-12-07): words as they are recognised.

The realtime handler writes partial and final transcripts here; the Face Insight page polls the snapshot.
Display only: nothing here feeds wake, attention or motion decisions.
"""

from __future__ import annotations
import time
import threading
from collections import deque


_MAX_LINES = 8
_lock = threading.Lock()
_lines: deque[dict[str, object]] = deque(maxlen=_MAX_LINES)
_partial: dict[str, str] = {"user": "", "assistant": ""}
_revision = 0


def _bump() -> None:
    global _revision
    _revision += 1


def set_partial(role: str, text: str) -> None:
    """Replace the in-progress words for ``role`` ("user" or "assistant")."""
    with _lock:
        _partial[role] = text
        _bump()


def append_partial(role: str, delta: str) -> None:
    """Add newly recognised words to the in-progress line for ``role``."""
    with _lock:
        _partial[role] = _partial.get(role, "") + delta
        _bump()


def finish(role: str, text: str) -> None:
    """Record a completed line and clear the in-progress words for ``role``."""
    with _lock:
        text = text.strip()
        if text:
            _lines.append({"role": role, "text": text, "at": time.time()})
        _partial[role] = ""
        _bump()


def snapshot() -> dict[str, object]:
    """Return the revision counter, recent final lines and current partials."""
    with _lock:
        return {"revision": _revision, "lines": list(_lines), "partial": dict(_partial)}
