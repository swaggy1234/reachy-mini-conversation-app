"""Hybrid learned-assisted arbiter: a *would-accept* simulation only (operator 2026-12-08).

Given the rule policy's behaviour, the learned models' calibrated predictions and the current context, it says
what a hybrid policy *would* choose and why. Nothing here is connected to the robot: the shadow process logs the
result next to the rule decision so that the hybrid policy can be validated offline before any supervised trial.

Order of precedence, highest first:
1. Safety and hard context: while the app is acquiring a face, surveying, the operator is off screen, the robot
   is answering, or no person is visible or remembered, the rules decide.
2. Hosting context: in co-hosting, only the rule policy addresses the audience (the models have too few
   "Co-host: audience" examples to be trusted with it).
3. Confidence: every model's calibrated confidence must reach ``min_confidence``.
4. Agreement: the recurrent and the frame models must agree on the label.
5. Stability: the same learned label for at least ``min_stable_s`` (no flicker).
Otherwise: fall back to the rules. Ambiguity the models cannot settle (e.g. who is addressed) is left to the LLM's
asynchronous intent through the host context; the arbiter never waits for it.
"""

from __future__ import annotations
from dataclasses import field, dataclass


RULE_ONLY = {"Co-host: audience"}


@dataclass
class Arbiter:
    """Accept the learned label only when safe, confident, agreeing and stable; otherwise fall back to rules."""

    min_confidence: float = 0.8
    min_stable_s: float = 1.0
    _label: str | None = None
    _since: float | None = None
    stats: dict = field(default_factory=dict)

    def decide(self, t: float, rule: str | None, preds: dict[str, tuple[str, float]], row: dict) -> dict:
        """Return {"would": label, "source": "learned"|"rules", "reason": ...}; never applied to motion."""
        labels = {p[0] for p in preds.values()}
        label = next(iter(labels)) if len(labels) == 1 else None
        if label != self._label:
            self._label, self._since = label, t
        reason = self._veto(t, rule, preds, row, label)
        out = {
            "would": rule if reason else label,
            "source": "rules" if reason else "learned",
            "reason": reason or "confident, agreeing and stable",
            "rule": rule,
        }
        self.stats[out["source"]] = self.stats.get(out["source"], 0) + 1
        return out

    def _veto(self, t: float, rule: str | None, preds: dict, row: dict, label: str | None) -> str | None:
        obs = row.get("obs") or {}
        if row.get("acquiring_face"):
            return "safety: acquiring a face"
        if row.get("survey"):
            return "safety: look-around survey"
        if row.get("offscreen"):
            return "safety: operator off screen"
        if row.get("responding") or obs.get("floor") == "robot":
            return "context: robot has the floor"
        if not row.get("n_visible") and not (obs.get("n_remembered") or row.get("n_remembered")):
            return "context: nobody visible or remembered"
        if obs.get("interaction_mode") == "co-hosting" or rule in RULE_ONLY or label in RULE_ONLY:
            return "hosting: co-host audience gaze stays rule-based"
        if not preds:
            return "no learned prediction"
        low = [name for name, (_, conf) in preds.items() if conf < self.min_confidence]
        if low:
            return "low confidence: " + ", ".join(low)
        if label is None:
            return "models disagree"
        if self._since is None or t - self._since < self.min_stable_s:
            return "not yet stable"
        return None
