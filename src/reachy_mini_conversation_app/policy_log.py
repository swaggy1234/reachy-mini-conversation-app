"""Per-frame (situation, chosen behaviour) log for training a learned gaze policy (operator 2026-12-07).

Behaviour cloning data: each camera frame writes one JSON line with what Reachy saw and heard (the inputs)
and which behaviour and target the hand-written policy chose (the label). Logging only: it never affects
motion. On when ``REACHY_MINI_POLICY_LOG=1``; files go to ``REACHY_MINI_POLICY_LOG_DIR`` (default
``~/reachy_policy_logs``), one file per app run.
"""

from __future__ import annotations
import os
import json
import math
import time
import logging
import threading
from typing import Any
from pathlib import Path


logger = logging.getLogger(__name__)

_FLUSH_S = 2.0


def enabled() -> bool:
    """Return True when ``REACHY_MINI_POLICY_LOG`` is set to a truthy value (default off)."""
    return os.getenv("REACHY_MINI_POLICY_LOG", "0").strip().lower() in {"1", "true", "on", "yes"}


def _clean(value: Any) -> Any:
    """JSON-safe: round floats, drop NaN/inf, recurse into containers."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_clean(v) for v in value]
    try:
        return _clean(float(value))  # numpy scalars
    except (TypeError, ValueError):
        return str(value)


class PolicyLog:
    """Buffered JSON-lines writer; safe to call from the detector thread every frame."""

    def __init__(self, directory: str | os.PathLike[str] | None = None) -> None:
        """Create the log directory (arg, env var, or ``~/reachy_policy_logs``) and a timestamped JSONL path."""
        root = Path(directory or os.getenv("REACHY_MINI_POLICY_LOG_DIR") or Path.home() / "reachy_policy_logs")
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / time.strftime("policy-%Y%m%d-%H%M%S.jsonl")
        self._lock = threading.Lock()
        self._buffer: list[str] = []
        self._flushed_at = time.monotonic()
        self.rows = 0
        self.last: dict[str, Any] | None = None
        logger.info("Policy log: recording each frame's situation and chosen behaviour to %s", self.path)

    def record(self, row: dict[str, Any]) -> None:
        """Buffer one cleaned, timestamped row (non-event rows become ``last``); flush every 2 s."""
        line = json.dumps(_clean({"t": time.time(), **row}), separators=(",", ":"))
        with self._lock:
            if "event" not in row:
                self.last = row
            self._buffer.append(line)
            self.rows += 1
            if time.monotonic() - self._flushed_at >= _FLUSH_S:
                self._flush_locked()

    def flush(self) -> None:
        """Write any buffered rows to disk now."""
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        self._flushed_at = time.monotonic()
        if not self._buffer:
            return
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(self._buffer) + "\n")
        except OSError:
            logger.warning("Policy log write failed; dropping %d rows", len(self._buffer), exc_info=True)
        self._buffer.clear()


_current: PolicyLog | None = None


def make() -> PolicyLog | None:
    """Create the process-wide policy log when enabled; return None if disabled or the directory fails."""
    global _current
    if not enabled():
        return None
    try:
        _current = PolicyLog()
    except OSError:
        logger.warning("Policy log disabled: cannot create the log directory", exc_info=True)
        return None
    return _current


DESIRED = frozenset(
    {
        "look_at_speaker",
        "maintain",
        "switch",
        "glance_cohost",
        "address_audience",
        "turn_taking",
        "crowd_pan",
        "wait",
    }
)


def feedback(note: str = "", kind: str = "bad_gaze", desired: str = "") -> dict[str, Any]:
    """Dashboard "Bad gaze": stamp this moment with the operator's note and what the policy was doing.

    ``desired`` is the operator's correction (what it should have done), a training label; unknown values are dropped.
    """
    log = _current
    if log is None:
        return {"ok": False, "error": "policy log is off (REACHY_MINI_POLICY_LOG=1)"}
    note = str(note or "").strip()[:500]
    context = log.last or {}
    log.record(
        {
            "event": kind,
            "note": note,
            "desired": desired if desired in DESIRED else None,
            "behaviour": context.get("behaviour"),
            "target": context.get("target"),
            "context": context,
        }
    )
    log.flush()
    logger.info(
        "Bad gaze marked (was %s → %s)%s", context.get("behaviour"), context.get("target"), f": {note}" if note else ""
    )
    return {"ok": True, "behaviour": context.get("behaviour"), "file": str(log.path)}
