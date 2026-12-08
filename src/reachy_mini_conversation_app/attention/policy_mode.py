"""Attention policy mode: which policy owns gaze selection (operator 2026-12-08).

``REACHY_MINI_ATTENTION_POLICY`` selects one of:

* ``rule`` (default): the hand-written social attention policy chooses every gaze target.
* ``shadow``: the rule policy still chooses every target; a separate read-only process
  (``policy_training/shadow_policy.py``) predicts alongside it and its status is shown on the dashboard.
* ``hybrid``: learned-assisted arbitration. **Disabled pending validation**: requesting it is logged and the
  rule policy stays in charge. Enabling it requires a validated model and the operator's explicit approval of
  a supervised trial; this module has no code path that lets a learned output reach MovementManager.

The policy mode is independent of the interaction mode (hosting / co-hosting): any policy mode can run under
either interaction mode.
"""

from __future__ import annotations
import os
import json
import time
import logging
from typing import Any
from pathlib import Path
from dataclasses import dataclass


logger = logging.getLogger(__name__)

MODES = ("rule", "shadow", "hybrid")
HYBRID_DISABLED_REASON = "hybrid disabled pending validation and operator-approved supervised trial"
_STATUS_STALE_S = 10.0


@dataclass(frozen=True)
class PolicyMode:
    """The requested and the effective attention policy mode."""

    requested: str
    effective: str
    reason: str | None = None

    @property
    def learned_controls_motion(self) -> bool:
        """Always False in this build: no learned output is ever applied to the motors."""
        return False


def resolve(value: str | None = None) -> PolicyMode:
    """Resolve the mode from ``value`` or the environment; hybrid and unknown values fall back to rule."""
    raw = (value if value is not None else os.getenv("REACHY_MINI_ATTENTION_POLICY", "rule")).strip().lower()
    if raw in ("", "rule", "rules", "rule-based"):
        return PolicyMode("rule", "rule")
    if raw in ("shadow", "learned-shadow", "learned_shadow"):
        return PolicyMode("shadow", "shadow")
    if raw in ("hybrid", "learned-assisted", "learned_assisted"):
        logger.warning("Attention policy 'hybrid' requested: %s; using the rule policy", HYBRID_DISABLED_REASON)
        return PolicyMode("hybrid", "rule", HYBRID_DISABLED_REASON)
    logger.warning("Unknown attention policy %r; using the rule policy", raw)
    return PolicyMode(raw, "rule", f"unknown mode {raw!r}")


def status_path() -> Path:
    """Where the read-only shadow process writes its status (``REACHY_MINI_NEURAL_STATUS``)."""
    default = Path.home() / "reachy_policy_logs" / "neural_status.json"
    return Path(os.getenv("REACHY_MINI_NEURAL_STATUS") or default)


def neural_status(mode: PolicyMode | None = None, path: Path | None = None) -> dict[str, Any]:
    """Dashboard view: the policy mode plus the shadow process's latest predictions (read-only)."""
    mode = mode or resolve()
    out: dict[str, Any] = {
        "policy_mode": {"requested": mode.requested, "effective": mode.effective, "reason": mode.reason},
        "learned_controls_motion": False,
        "hybrid_enabled": False,
        "shadow": None,
    }
    target = path or status_path()
    try:
        shadow = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError:
        out["shadow_error"] = "shadow process not running"
        return out
    except (OSError, ValueError) as exc:
        out["shadow_error"] = f"unreadable status: {exc.__class__.__name__}"
        return out
    if isinstance(shadow, dict):
        age = time.time() - float(shadow.get("written_at") or 0.0)
        shadow["age_s"] = round(age, 1)
        shadow["stale"] = age > _STATUS_STALE_S
        out["shadow"] = shadow
    return out
