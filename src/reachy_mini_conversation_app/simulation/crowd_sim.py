"""Isolated virtual-crowd simulator for MultipartyAttentionPolicy.

Canonical import::

    from reachy_mini_conversation_app.simulation.crowd_sim import CrowdSimulator

Compatibility shim (same module object)::

    from reachy_mini_conversation_app.multiparty_crowd_sim import CrowdSimulator

Safety:
- Never imports MovementManager, PeopleGaze, identity stores, or camera code.
- Synthetic tracks never enter production face tracking or the identity DB.
- Calls the attention policy only through IsolatedAttentionAdapter.
- Does not command physical motors (simulator / :8767 only).
"""

from __future__ import annotations
import random
from typing import Any, Literal
from dataclasses import field, replace, dataclass
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app.parcs.host import InteractionOrchestrator
from reachy_mini_conversation_app.attention.group_gaze import select_group_gaze
from reachy_mini_conversation_app.multiparty_attention import (
    VisiblePerson,
    SpeakerEvidence,
    ConversationState,
    MultipartyDecision,
    MultipartyAttentionPolicy,
    speaker_is_verified,
)
from reachy_mini_conversation_app.attention.doa_history import DoASample
from reachy_mini_conversation_app.attention.social_attention import SocialConfig, SocialAttentionPolicy
from reachy_mini_conversation_app.attention.speech_direction import DirectionProposal, SpeechDirectionAdapter
from reachy_mini_conversation_app.attention.speaker_evidence_adapter import SpeakerEvidenceAdapter


EvidenceMode = Literal["none", "doa_uncertain", "voice", "sole_visible"]


@dataclass(frozen=True)
class PerceptionNoise:
    """Deterministic perception uncertainty (fixed seed)."""

    seed: int = 7
    coord_noise_px: float = 0.0
    dropout_prob: float = 0.0
    observation_delay_s: float = 0.0
    doa_wrong_prob: float = 0.0
    doa_ambiguous: bool = False


@dataclass(frozen=True)
class SimPerson:
    """One synthetic participant (not a production track)."""

    track_id: int
    label: str
    x: float
    y: float = 360.0
    box_w: float = 120.0
    box_h: float = 150.0
    visible: bool = True
    identity_name: str | None = None
    true_id: int | None = None  # stable identity across track reassignment

    @property
    def box_area(self) -> float:
        """Return the face box area in pixels."""
        return float(self.box_w * self.box_h)

    def as_visible(
        self,
        *,
        observation_age_s: float = 0.05,
        x: float | None = None,
        y: float | None = None,
    ) -> VisiblePerson | None:
        """Return this person as a policy ``VisiblePerson`` (optionally at a noisy position), or None if hidden."""
        if not self.visible:
            return None
        return VisiblePerson(
            track_id=self.track_id,
            center_xy=(self.x if x is None else x, self.y if y is None else y),
            box_area=self.box_area,
            identity_name=self.identity_name,
            observation_age_s=observation_age_s,
        )


@dataclass(frozen=True)
class SimEvent:
    """Timed scripted change (deterministic)."""

    t: float
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class SimFrame:
    """One simulator tick snapshot for UI / metrics."""

    t: float
    step: int
    scenario: str
    people: list[dict[str, Any]]
    gt_speakers: list[int]
    detected_speaker_id: int | None
    verified_speaker_id: int | None
    believed_speaker_id: int | None  # alias of evidence fed to policy
    believed_source: str
    believed_verified: bool
    proposed_gaze_id: int | None
    addressee_id: int | None
    reason: str
    confidence: float
    dwell_s: float
    switch: bool
    switch_suppressed: bool
    suppressed_reason: str | None
    conversation_state: str
    incorrect_speaker_switch: bool
    unknown_speaker_hold: bool
    silence: bool
    notes: str = ""
    social: dict[str, object] = field(default_factory=dict)
    group_selection: dict[str, object] = field(default_factory=dict)


class IsolatedAttentionAdapter:
    """Sole bridge from simulation → MultipartyAttentionPolicy (no motors)."""

    def __init__(self, policy: MultipartyAttentionPolicy | None = None) -> None:
        """Wrap ``policy`` (or a default one) plus a social policy with glances and backchannels enabled."""
        self.policy = policy or MultipartyAttentionPolicy()
        self.social = SocialAttentionPolicy(SocialConfig(glances=True, backchannels=True))
        self._gaze_since_t: float | None = None
        self._last_gaze: int | None = None

    def reset(self) -> None:
        """Replace both policies with fresh instances and clear gaze-dwell tracking."""
        self.policy = MultipartyAttentionPolicy()
        self.social = SocialAttentionPolicy(self.social.config)
        self._gaze_since_t = None
        self._last_gaze = None

    def decide(
        self,
        *,
        people: list[VisiblePerson],
        evidence: SpeakerEvidence,
        conversation_state: ConversationState,
        addressee_id: int | None,
        previous_gaze_id: int | None,
        now: float,
        responding: bool = False,
        audience: str = "speaker",
    ) -> MultipartyDecision:
        """Run the multiparty policy for one frame and track how long the gaze has held its target."""
        decision = self.policy.decide(
            people=people,
            speaker=evidence,
            conversation_state=conversation_state,
            addressee_id=addressee_id,
            previous_gaze_id=previous_gaze_id,
            now=now,
            responding=responding,
            audience=audience,
        )
        if decision.gaze_track_id != self._last_gaze:
            self._last_gaze = decision.gaze_track_id
            self._gaze_since_t = now
        elif self._gaze_since_t is None:
            self._gaze_since_t = now
        return decision

    def dwell_s(self, now: float) -> float:
        """Return seconds the current gaze target has been held, or 0.0 before any decision."""
        if self._gaze_since_t is None:
            return 0.0
        return max(0.0, now - self._gaze_since_t)


def _layout(n: int, width: float = 1280.0) -> list[tuple[float, float]]:
    if n <= 0:
        return []
    margin = 160.0
    if n == 1:
        return [(width / 2.0, 360.0)]
    span = width - 2 * margin
    return [(margin + span * i / (n - 1), 360.0) for i in range(n)]


def build_people(n: int, *, named: bool = False) -> list[SimPerson]:
    """Return ``n`` simulated people spread evenly across the frame, optionally named."""
    positions = _layout(n)
    people: list[SimPerson] = []
    for i, (x, y) in enumerate(positions):
        tid = i + 1
        label = chr(ord("A") + i) if i < 26 else str(tid)
        name = f"Person{label}" if named else None
        people.append(
            SimPerson(
                track_id=tid,
                label=label,
                x=x,
                y=y,
                identity_name=name,
                true_id=tid,
            )
        )
    return people


def scenario_catalog() -> dict[str, list[SimEvent]]:
    """Deterministic scenario scripts (time in simulated seconds)."""
    return {
        "social_single_to_group_reply": [
            SimEvent(0.0, "spawn", {"n": 1}),
            SimEvent(1.0, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(4.0, "enter", {"id": 2, "x": 900}),
            SimEvent(6.0, "speak", {"ids": [], "mode": "none"}),
            SimEvent(6.0, "addressee", {"id": 1}),
            SimEvent(6.0, "state", {"state": "SPEAKING"}),
            SimEvent(7.0, "addressee", {"id": 2, "explicit": True}),
            SimEvent(9.0, "end"),
        ],
        "social_arrival_and_occlusion": [
            SimEvent(0.0, "spawn", {"n": 2}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.4, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(3.8, "enter", {"id": 3, "x": 850}),
            SimEvent(4.0, "enter", {"id": 4, "x": 1100}),
            SimEvent(4.5, "leave", {"id": 4}),
            SimEvent(6.0, "hide", {"id": 1}),
            SimEvent(6.5, "show", {"id": 1}),
            SimEvent(9.0, "end"),
        ],
        "social_uncertain_and_offscreen": [
            SimEvent(0.0, "spawn", {"n": 5}),
            SimEvent(0.4, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(4.0, "speak", {"ids": [2, 3], "mode": "doa_uncertain"}),
            SimEvent(6.0, "speak", {"ids": [], "mode": "none"}),
            SimEvent(6.1, "offscreen_request"),
            SimEvent(7.1, "offscreen_request", {"active": False}),
            SimEvent(8.0, "end"),
        ],
        "n2_natural_alt": [
            SimEvent(0.0, "spawn", {"n": 2}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.4, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(2.2, "speak", {"ids": [], "mode": "none"}),  # brief pause
            SimEvent(2.6, "speak", {"ids": [2], "mode": "voice"}),
            SimEvent(4.4, "speak", {"ids": [], "mode": "none"}),
            SimEvent(4.9, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(6.8, "speak", {"ids": [2], "mode": "voice"}),
            SimEvent(8.5, "end", {}),
        ],
        "n2_turns": [
            SimEvent(0.0, "spawn", {"n": 2}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.5, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(3.0, "speak", {"ids": [2], "mode": "voice"}),
            SimEvent(5.5, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(8.0, "end", {}),
        ],
        "n3_turns": [
            SimEvent(0.0, "spawn", {"n": 3}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.5, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(2.5, "speak", {"ids": [2], "mode": "voice"}),
            SimEvent(4.5, "speak", {"ids": [3], "mode": "voice"}),
            SimEvent(6.5, "end", {}),
        ],
        "n4_crowd_hold": [
            SimEvent(0.0, "spawn", {"n": 4}),
            SimEvent(0.0, "state", {"state": "IDLE"}),
            SimEvent(0.5, "addressee", {"id": 2}),
            SimEvent(1.0, "speak", {"ids": [4], "mode": "doa_uncertain"}),
            SimEvent(2.5, "speak", {"ids": [], "mode": "none"}),
            SimEvent(4.0, "end", {}),
        ],
        "n5_voice_priority": [
            SimEvent(0.0, "spawn", {"n": 5}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.5, "speak", {"ids": [3], "mode": "voice"}),
            SimEvent(3.0, "speak", {"ids": [1], "mode": "doa_uncertain"}),
            SimEvent(4.0, "speak", {"ids": [5], "mode": "voice"}),
            SimEvent(6.5, "end", {}),
        ],
        "interrupt": [
            SimEvent(0.0, "spawn", {"n": 2}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.5, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(1.2, "speak", {"ids": [2], "mode": "voice"}),
            SimEvent(3.5, "end", {}),
        ],
        "overlap": [
            SimEvent(0.0, "spawn", {"n": 2}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.5, "speak", {"ids": [1, 2], "mode": "none"}),
            SimEvent(2.5, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(4.5, "end", {}),
        ],
        "long_silence": [
            SimEvent(0.0, "spawn", {"n": 3}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.4, "addressee", {"id": 2}),
            SimEvent(0.5, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(2.0, "speak", {"ids": [], "mode": "none"}),
            SimEvent(7.0, "speak", {"ids": [3], "mode": "voice"}),
            SimEvent(9.0, "end", {}),
        ],
        "enter_leave": [
            SimEvent(0.0, "spawn", {"n": 2}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.5, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(2.0, "enter", {"id": 3, "x": 1100.0, "label": "C"}),
            SimEvent(3.5, "leave", {"id": 1}),
            SimEvent(5.0, "end", {}),
        ],
        "speaker_walk": [
            SimEvent(0.0, "spawn", {"n": 3}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.4, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(1.0, "walk", {"id": 1, "x": 1000.0, "duration": 2.5}),
            SimEvent(4.0, "speak", {"ids": [2], "mode": "voice"}),
            SimEvent(6.0, "end", {}),
        ],
        "cross": [
            SimEvent(0.0, "spawn", {"n": 2}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.5, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(2.0, "move", {"id": 1, "x": 900.0}),
            SimEvent(2.0, "move", {"id": 2, "x": 300.0}),
            SimEvent(4.0, "end", {}),
        ],
        "silent_closer": [
            SimEvent(0.0, "spawn", {"n": 2}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.5, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(2.0, "speak", {"ids": [], "mode": "none"}),
            SimEvent(2.2, "resize", {"id": 2, "box_w": 280.0, "box_h": 320.0}),
            SimEvent(2.2, "move", {"id": 2, "x": 640.0}),
            SimEvent(4.5, "end", {}),
        ],
        "speaker_dropout": [
            SimEvent(0.0, "spawn", {"n": 2}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.5, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(2.0, "hide", {"id": 1}),
            SimEvent(3.5, "show", {"id": 1}),
            SimEvent(5.0, "end", {}),
        ],
        "no_evidence": [
            SimEvent(0.0, "spawn", {"n": 3}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.5, "addressee", {"id": 2}),
            SimEvent(1.0, "speak", {"ids": [], "mode": "none"}),
            SimEvent(2.0, "speak", {"ids": [1], "mode": "doa_uncertain"}),
            SimEvent(3.5, "end", {}),
        ],
        "unknown_speaker": [
            SimEvent(0.0, "spawn", {"n": 3}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.3, "addressee", {"id": 2}),
            SimEvent(0.5, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(2.0, "speak", {"ids": [99], "mode": "none"}),  # GT offscreen/unknown; no evidence
            SimEvent(4.5, "speak", {"ids": [3], "mode": "voice"}),
            SimEvent(6.5, "end", {}),
        ],
        "noisy_doa": [
            SimEvent(0.0, "noise", {"seed": 11, "coord_noise_px": 12.0, "doa_wrong_prob": 0.55}),
            SimEvent(0.0, "spawn", {"n": 3}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.4, "addressee", {"id": 1}),
            SimEvent(0.5, "speak", {"ids": [1], "mode": "doa_uncertain"}),
            SimEvent(2.0, "speak", {"ids": [2], "mode": "doa_uncertain"}),
            SimEvent(3.5, "speak", {"ids": [1], "mode": "doa_uncertain"}),
            SimEvent(5.0, "end", {}),
        ],
        "tracking_loss_delay": [
            SimEvent(
                0.0, "noise", {"seed": 19, "coord_noise_px": 8.0, "dropout_prob": 0.15, "observation_delay_s": 0.25}
            ),
            SimEvent(0.0, "spawn", {"n": 2}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.5, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(2.5, "speak", {"ids": [2], "mode": "voice"}),
            SimEvent(5.0, "end", {}),
        ],
        "track_reassign": [
            SimEvent(0.0, "spawn", {"n": 2}),
            SimEvent(0.0, "state", {"state": "LISTENING"}),
            SimEvent(0.5, "speak", {"ids": [1], "mode": "voice"}),
            SimEvent(2.0, "reassign", {"old_id": 1, "new_id": 11}),
            SimEvent(2.2, "speak", {"ids": [11], "mode": "voice"}),
            SimEvent(4.5, "end", {}),
        ],
    }


@dataclass
class CrowdSimulator:
    """Deterministic, pausable, steppable virtual crowd runner."""

    dt: float = 0.1
    seed: int = 7
    adapter: IsolatedAttentionAdapter = field(default_factory=IsolatedAttentionAdapter)
    scenario_name: str = "n2_natural_alt"
    events: list[SimEvent] = field(default_factory=list)
    people: dict[int, SimPerson] = field(default_factory=dict)
    t: float = 0.0
    step_i: int = 0
    paused: bool = False
    finished: bool = False
    gt_speakers: set[int] = field(default_factory=set)
    evidence_mode: EvidenceMode = "none"
    evidence_ids: list[int] = field(default_factory=list)
    conversation_state: ConversationState = "IDLE"
    addressee_id: int | None = None
    responding: bool = False
    interaction: InteractionOrchestrator | None = None
    offscreen_request: bool = False
    explicit_target: int | None = None
    directional_target: int | None = None
    direction_adapter: SpeechDirectionAdapter = field(default_factory=SpeechDirectionAdapter)
    audience: str = "speaker"
    frames: list[SimFrame] = field(default_factory=list)
    noise: PerceptionNoise = field(default_factory=PerceptionNoise)
    _rng: random.Random = field(default_factory=lambda: random.Random(7))
    _event_index: int = 0
    _prev_proposed: int | None = None
    _walks: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)
    # walk_id -> (x0, x1, t0, duration)
    _gt_speak_started: dict[int, float] = field(default_factory=dict)
    _switch_latencies: list[float] = field(default_factory=list)

    def load(self, scenario_name: str, *, seed: int | None = None) -> None:
        """Load scenario ``scenario_name`` (optionally reseeding) and reset runtime state."""
        catalog = scenario_catalog()
        if scenario_name not in catalog:
            raise KeyError(f"unknown scenario: {scenario_name}")
        self.scenario_name = scenario_name
        self.events = list(catalog[scenario_name])
        if seed is not None:
            self.seed = seed
        self.reset_runtime()

    def reset_runtime(self) -> None:
        """Reset people, time, evidence, frames and RNGs to the start of the loaded scenario."""
        self.adapter.reset()
        self.people = {}
        self.t = 0.0
        self.step_i = 0
        self.paused = False
        self.finished = False
        self.gt_speakers = set()
        self.evidence_mode = "none"
        self.evidence_ids = []
        self.conversation_state = "IDLE"
        self.addressee_id = None
        self.responding = False
        self.offscreen_request = False
        self.explicit_target = None
        self.directional_target = None
        self.direction_adapter = SpeechDirectionAdapter(
            reflect=self.direction_adapter.reflect, hold_s=self.direction_adapter.hold_s
        )
        self.audience = "speaker"
        self.frames = []
        self.noise = PerceptionNoise(seed=self.seed)
        self._rng = random.Random(self.seed)
        self._event_index = 0
        self._prev_proposed = None
        self._walks = {}
        self._gt_speak_started = {}
        self._switch_latencies = []

    def list_scenarios(self) -> list[str]:
        """Return the sorted scenario names."""
        return sorted(scenario_catalog().keys())

    def _apply_due_events(self) -> None:
        while self._event_index < len(self.events) and self.events[self._event_index].t <= self.t + 1e-9:
            ev = self.events[self._event_index]
            self._event_index += 1
            self._apply_event(ev)

    def _apply_event(self, ev: SimEvent) -> None:
        kind = ev.kind
        p = ev.payload
        if kind == "offscreen_request":
            self.offscreen_request = bool(p.get("active", True))
        elif kind == "noise":
            self.noise = PerceptionNoise(
                seed=int(p.get("seed", self.seed)),
                coord_noise_px=float(p.get("coord_noise_px", 0.0)),
                dropout_prob=float(p.get("dropout_prob", 0.0)),
                observation_delay_s=float(p.get("observation_delay_s", 0.0)),
                doa_wrong_prob=float(p.get("doa_wrong_prob", 0.0)),
                doa_ambiguous=bool(p.get("doa_ambiguous", False)),
            )
            self._rng = random.Random(self.noise.seed)
        elif kind == "spawn":
            for person in build_people(int(p.get("n", 2)), named=bool(p.get("named", False))):
                self.people[person.track_id] = person
        elif kind == "state":
            self.conversation_state = p.get("state", "IDLE")
        elif kind == "addressee":
            self.addressee_id = int(p["id"]) if p.get("id") is not None else None
            self.explicit_target = self.addressee_id if p.get("explicit") else None
        elif kind == "speak":
            ids = [int(i) for i in p.get("ids", [])]
            self.gt_speakers = set(ids)
            mode = p.get("mode", "none")
            self.evidence_mode = mode
            visible_ids = [x.track_id for x in self.people.values() if x.visible]
            if mode == "voice" and ids:
                # Voice only if the GT id is currently a visible track.
                self.evidence_ids = [ids[0]] if ids[0] in visible_ids or ids[0] in self.people else []
                if not self.evidence_ids:
                    self.evidence_mode = "none"
            elif mode == "doa_uncertain" and ids:
                claimed = ids[0]
                if self.noise.doa_wrong_prob > 0 and visible_ids:
                    if self._rng.random() < self.noise.doa_wrong_prob:
                        others = [i for i in visible_ids if i != claimed] or visible_ids
                        claimed = self._rng.choice(others)
                if self.noise.doa_ambiguous:
                    self.evidence_ids = []
                    self.evidence_mode = "none"
                else:
                    self.evidence_ids = [claimed]
            elif mode == "sole_visible":
                self.evidence_ids = visible_ids[:1]
            else:
                self.evidence_ids = []
            for sid in ids:
                if sid not in self._gt_speak_started:
                    self._gt_speak_started[sid] = self.t
            # Clear start times for people no longer speaking.
            self._gt_speak_started = {k: v for k, v in self._gt_speak_started.items() if k in self.gt_speakers}
            for sid in self.gt_speakers:
                self._gt_speak_started.setdefault(sid, self.t)
        elif kind == "enter":
            tid = int(p["id"])
            self.people[tid] = SimPerson(
                track_id=tid,
                label=str(p.get("label", f"P{tid}")),
                x=float(p.get("x", 1000.0)),
                y=float(p.get("y", 360.0)),
                identity_name=p.get("identity_name"),
                true_id=tid,
            )
        elif kind == "leave" or kind == "hide":
            tid = int(p["id"])
            if tid in self.people:
                self.people[tid] = replace(self.people[tid], visible=False)
            if kind == "leave":
                self.gt_speakers.discard(tid)
                self._gt_speak_started.pop(tid, None)
                if tid in self.evidence_ids:
                    self.evidence_ids.remove(tid)
                if not self.gt_speakers:
                    self.evidence_mode = "none"
                    self.evidence_ids.clear()
        elif kind == "show":
            tid = int(p["id"])
            if tid in self.people:
                self.people[tid] = replace(self.people[tid], visible=True)
        elif kind == "move":
            tid = int(p["id"])
            if tid in self.people:
                self.people[tid] = replace(self.people[tid], x=float(p["x"]))
        elif kind == "walk":
            tid = int(p["id"])
            if tid in self.people:
                cur = self.people[tid]
                self._walks[tid] = (cur.x, float(p["x"]), self.t, float(p.get("duration", 2.0)))
        elif kind == "resize":
            tid = int(p["id"])
            if tid in self.people:
                cur = self.people[tid]
                self.people[tid] = replace(
                    cur,
                    box_w=float(p.get("box_w", cur.box_w)),
                    box_h=float(p.get("box_h", cur.box_h)),
                )
        elif kind == "reassign":
            old_id = int(p["old_id"])
            new_id = int(p["new_id"])
            if old_id in self.people and new_id not in self.people:
                old = self.people.pop(old_id)
                self.people[new_id] = replace(old, track_id=new_id, true_id=old.true_id or old_id)
                if old_id in self.gt_speakers:
                    self.gt_speakers.discard(old_id)
                    self.gt_speakers.add(new_id)
                if self.addressee_id == old_id:
                    self.addressee_id = new_id
                if self.evidence_ids == [old_id]:
                    self.evidence_ids = [new_id]
                if self.adapter._last_gaze == old_id:
                    self.adapter._last_gaze = new_id
                if self._prev_proposed == old_id:
                    self._prev_proposed = new_id
        elif kind == "end":
            self.finished = True

    def _advance_walks(self) -> None:
        done: list[int] = []
        for tid, (x0, x1, t0, dur) in self._walks.items():
            if tid not in self.people:
                done.append(tid)
                continue
            u = 0.0 if dur <= 0 else min(1.0, max(0.0, (self.t - t0) / dur))
            # Smoothstep for less robotic motion.
            u_s = u * u * (3 - 2 * u)
            x = x0 + (x1 - x0) * u_s
            self.people[tid] = replace(self.people[tid], x=x)
            if u >= 1.0:
                done.append(tid)
        for tid in done:
            self._walks.pop(tid, None)

    def _perception_visible(self) -> list[VisiblePerson]:
        visible: list[VisiblePerson] = []
        delay = self.noise.observation_delay_s
        age = 0.05 + delay
        for person in sorted(self.people.values(), key=lambda x: x.track_id):
            if not person.visible:
                continue
            if self.noise.dropout_prob > 0 and self._rng.random() < self.noise.dropout_prob:
                continue
            nx, ny = person.x, person.y
            if self.noise.coord_noise_px > 0:
                nx += self._rng.uniform(-self.noise.coord_noise_px, self.noise.coord_noise_px)
                ny += self._rng.uniform(-self.noise.coord_noise_px * 0.4, self.noise.coord_noise_px * 0.4)
            vp = person.as_visible(observation_age_s=age, x=nx, y=ny)
            if vp is not None:
                visible.append(vp)
        return visible

    def _evidence(self, visible: list[VisiblePerson]) -> tuple[SpeakerEvidence, int | None, int | None]:
        """Return (policy_evidence, detected_id, verified_id).

        Ground-truth speaker ids are NEVER passed into the adapter/policy —
        only noisy/synthetic claims that mirror live evidence channels.
        """
        visible_ids = {p.track_id for p in visible}
        detected: int | None = None
        if self.evidence_mode == "doa_uncertain" and self.evidence_ids:
            detected = self.evidence_ids[0]
        elif self.evidence_mode == "voice" and self.evidence_ids:
            detected = self.evidence_ids[0]
        elif self.evidence_mode == "sole_visible" and len(visible) == 1:
            detected = visible[0].track_id

        voice = self.evidence_ids[0] if self.evidence_mode == "voice" and self.evidence_ids else None
        doa = self.evidence_ids[0] if self.evidence_mode == "doa_uncertain" and self.evidence_ids else None
        # Speech activity from evidence channel / GT presence as activity only (boolean),
        # not as an identity label for the policy.
        speech_active = bool(self.gt_speakers)
        if voice is not None and voice not in visible_ids:
            voice = None
        if doa is not None and doa not in visible_ids:
            doa = None

        overlapping = len(self.gt_speakers) > 1 and self.evidence_mode == "none"
        offscreen = bool(self.gt_speakers) and not any(s in visible_ids for s in self.gt_speakers)
        packet = SpeakerEvidenceAdapter().adapt_from_sim_claims(
            people=visible,
            now=self.t,
            speech_active=speech_active,
            voice_track_id=voice,
            doa_track_id=doa,
            doa_confident=bool(doa is not None) and self.noise.doa_wrong_prob < 0.5,
            doa_angle_rad=None,
            overlapping=overlapping,
            offscreen=offscreen,
            audio_delay_s=self.noise.observation_delay_s,
        )
        evidence = packet.to_policy_evidence()
        verified = evidence.track_id if packet.verified else None
        if not speech_active or overlapping:
            detected = None
        elif detected not in visible_ids:
            detected = packet.detected_track_id
        return evidence, detected, verified

    def observe_direction(
        self,
        samples: Sequence[DoASample],
        pose: NDArray[np.float64],
        bearings: Mapping[int, float],
        *,
        vad: bool | None,
        speech_started: float | None,
        assistant_speaking: bool,
        overlapping: bool,
    ) -> DirectionProposal:
        """Feed timestamped observations into the same direction adapter as live gaze."""
        self.direction_adapter.observe_pose(self.t, pose)
        proposal = self.direction_adapter.propose(
            samples,
            bearings,
            now=self.t,
            vad=vad,
            speech_started=speech_started,
            assistant_speaking=assistant_speaking,
            overlapping=overlapping,
        )
        self.directional_target = proposal.track_id
        return proposal

    def tick(self) -> SimFrame | None:
        """Advance one step (events, walks, perception, policy) and return the new frame; return the last frame when paused or finished."""
        if self.paused or self.finished:
            return self.frames[-1] if self.frames else None
        self._apply_due_events()
        self._advance_walks()
        visible_people = self._perception_visible()
        evidence, detected, verified = self._evidence(visible_people)
        host_context = (
            self.interaction.attention(
                evidence,
                now=self.t,
                speech_active=bool(self.gt_speakers) or self.directional_target is not None,
                directional_track_id=(
                    self.directional_target
                    if self.adapter.social.last is not None
                    and self.adapter.social.last.primary == self.directional_target
                    and self.adapter.social.last.reason == "provisional_direction"
                    else None
                ),
            )
            if self.interaction is not None
            else None
        )
        previous = self.adapter._last_gaze
        dwell_before = self.adapter.dwell_s(self.t)
        decision = self.adapter.decide(
            people=visible_people,
            evidence=evidence,
            conversation_state=self.conversation_state,
            addressee_id=self.addressee_id,
            previous_gaze_id=previous,
            now=self.t,
            responding=self.responding,
            audience=self.audience,
        )
        switched = (
            decision.gaze_track_id != self._prev_proposed
            and self._prev_proposed is not None
            and decision.gaze_track_id is not None
        )
        dwell_now = dwell_before if switched else self.adapter.dwell_s(self.t)
        if switched and decision.gaze_track_id in self._gt_speak_started:
            self._switch_latencies.append(max(0.0, self.t - self._gt_speak_started[decision.gaze_track_id]))
        silence = len(self.gt_speakers) == 0
        incorrect = bool(
            switched
            and self.gt_speakers
            and decision.gaze_track_id not in self.gt_speakers
            and evidence.source == "doa_uncertain"
            and not decision.switch_suppressed
        )
        unknown_hold = bool(
            (not speaker_is_verified(evidence.source))
            and (
                silence
                or len(self.gt_speakers) > 1
                or (self.gt_speakers and next(iter(self.gt_speakers)) not in {p.track_id for p in visible_people})
            )
            and (
                decision.hold
                or decision.switch_suppressed
                or "hold" in decision.reason
                or "ambiguous" in decision.reason
                or "addressee" in decision.reason
            )
        )
        # Display positions: true state (noise applied only to policy inputs).
        people_rows = []
        for p in sorted(self.people.values(), key=lambda x: x.track_id):
            people_rows.append(
                {
                    "track_id": p.track_id,
                    "true_id": p.true_id,
                    "label": p.label,
                    "x": p.x,
                    "y": p.y,
                    "box_w": p.box_w,
                    "box_h": p.box_h,
                    "visible": p.visible,
                    "identity": p.identity_name,
                    "is_gt_speaker": p.track_id in self.gt_speakers,
                    "is_detected": p.track_id == detected,
                    "is_verified": p.track_id == verified,
                    "is_proposed": p.track_id == decision.gaze_track_id,
                    "is_addressee": p.track_id == self.addressee_id,
                }
            )
        social = self.adapter.social.advance(
            now=self.t,
            people=visible_people,
            speaker=evidence,
            conversation_state=(
                self.conversation_state
                if host_context is None
                else "SPEAKING"
                if host_context.responding
                else "LISTENING"
            ),
            addressee_id=self.addressee_id if host_context is None else host_context.addressee_id,
            responding=self.responding if host_context is None else host_context.responding,
            speech_active=bool(self.gt_speakers) or self.directional_target is not None,
            directional_target=self.directional_target,
            offscreen_request=self.offscreen_request,
            explicit_target=self.explicit_target if host_context is None else None,
            group_addressed=host_context is not None and host_context.group_addressed,
            allow_glance=host_context is None or host_context.allow_glance,
            topic_boundary=host_context is not None and host_context.topic_boundary,
        )
        ids = {person.track_id for person in visible_people}
        group = select_group_gaze(
            social,
            ids,
            ids,
            now=self.t,
            enabled=True,
            allow_glance=host_context is None or host_context.allow_glance,
            audible_boundary_confirmed=True,
        )
        frame = SimFrame(
            t=round(self.t, 3),
            step=self.step_i,
            scenario=self.scenario_name,
            people=people_rows,
            gt_speakers=sorted(self.gt_speakers),
            detected_speaker_id=detected,
            verified_speaker_id=verified,
            believed_speaker_id=evidence.track_id if evidence.fresh else None,
            believed_source=evidence.source,
            believed_verified=speaker_is_verified(evidence.source),
            proposed_gaze_id=decision.gaze_track_id,
            addressee_id=self.addressee_id,
            reason=decision.reason,
            confidence=decision.confidence,
            dwell_s=round(dwell_now, 3),
            switch=switched,
            switch_suppressed=decision.switch_suppressed,
            suppressed_reason=decision.suppressed_reason,
            conversation_state=self.conversation_state,
            incorrect_speaker_switch=incorrect,
            unknown_speaker_hold=unknown_hold,
            silence=silence,
            notes=f"noise_seed={self.noise.seed}",
            social=social.snapshot(),
            group_selection={"target": group.target, "reason": group.reason, "owns_gaze": group.owns_gaze},
        )
        self.frames.append(frame)
        self._prev_proposed = decision.gaze_track_id
        self.step_i += 1
        self.t = round(self.t + self.dt, 6)
        if self._event_index >= len(self.events) and not self.finished:
            if self.frames and self.t > self.events[-1].t + 1.0:
                self.finished = True
        return frame

    def step(self, n: int = 1) -> list[SimFrame]:
        """Run up to ``n`` ticks even if paused (restoring the pause flag) and return the frames produced."""
        out: list[SimFrame] = []
        was_paused = self.paused
        self.paused = False
        for _ in range(max(1, n)):
            if self.finished:
                break
            frame = self.tick()
            if frame is not None:
                out.append(frame)
        self.paused = was_paused
        return out

    def run_all(self, max_steps: int = 800) -> list[SimFrame]:
        """Tick until finished or ``max_steps`` and return all frames."""
        self.paused = False
        while not self.finished and self.step_i < max_steps:
            self.tick()
        return list(self.frames)

    def timeline(self) -> list[dict[str, Any]]:
        """Return the timeline summary of the recorded frames."""
        return build_timeline(self.frames)

    def snapshot(self) -> dict[str, Any]:
        """Return run state, the latest and recent frames, timeline, metrics and safety flags for the UI."""
        latest = self.frames[-1] if self.frames else None
        return {
            "scenario": self.scenario_name,
            "seed": self.seed,
            "t": self.t,
            "step": self.step_i,
            "paused": self.paused,
            "finished": self.finished,
            "scenarios": self.list_scenarios(),
            "latest": None if latest is None else latest.__dict__,
            "frames": [f.__dict__ for f in self.frames[-180:]],
            "timeline": self.timeline(),
            "metrics": compute_metrics(self.frames, switch_latencies=self._switch_latencies),
            "safety": {
                "production_isolated": True,
                "motors_connected": False,
                "identity_db_connected": False,
                "camera_connected": False,
                "multiparty_flag_required": "0",
            },
        }


def build_timeline(frames: list[SimFrame]) -> list[dict[str, Any]]:
    """Compact timeline of speaker turns, gaze holds, and switches."""
    if not frames:
        return []
    events: list[dict[str, Any]] = []
    prev_gt: tuple[int, ...] | None = None
    prev_gaze: int | None = None
    gaze_start = frames[0].t
    previous_social: tuple[object, ...] | None = None
    for f in frames:
        signature = tuple(f.social.get(key) for key in ("mode", "primary", "glance", "reason"))
        if signature != previous_social and f.social:
            events.append({"t": f.t, "kind": "social_attention", **f.social})
            previous_social = signature
        gt = tuple(f.gt_speakers)
        if gt != prev_gt:
            events.append(
                {
                    "t": f.t,
                    "kind": "speaker_turn",
                    "gt_speakers": list(gt),
                    "detected": f.detected_speaker_id,
                    "verified": f.verified_speaker_id,
                }
            )
            prev_gt = gt
        if f.switch:
            events.append(
                {
                    "t": f.t,
                    "kind": "gaze_switch",
                    "from": prev_gaze,
                    "to": f.proposed_gaze_id,
                    "dwell_before_s": f.dwell_s,
                    "reason": f.reason,
                    "suppressed": False,
                }
            )
            gaze_start = f.t
        elif f.switch_suppressed:
            events.append(
                {
                    "t": f.t,
                    "kind": "gaze_switch_suppressed",
                    "from": f.proposed_gaze_id,
                    "to": None,
                    "reason": f.suppressed_reason or f.reason,
                    "suppressed": True,
                }
            )
        if f.proposed_gaze_id != prev_gaze and not f.switch:
            # first frame / seed
            if prev_gaze is None and f.proposed_gaze_id is not None:
                events.append(
                    {
                        "t": f.t,
                        "kind": "gaze_hold_start",
                        "to": f.proposed_gaze_id,
                        "reason": f.reason,
                    }
                )
                gaze_start = f.t
        prev_gaze = f.proposed_gaze_id
    if frames:
        events.append(
            {
                "t": frames[-1].t,
                "kind": "gaze_hold_end",
                "to": frames[-1].proposed_gaze_id,
                "dwell_s": round(frames[-1].t - gaze_start, 3),
            }
        )
    return events


def compute_metrics(
    frames: list[SimFrame],
    *,
    switch_latencies: list[float] | None = None,
) -> dict[str, Any]:
    """Return gaze-switch, dwell, accuracy and latency metrics for ``frames``."""
    if not frames:
        return {
            "steps": 0,
            "gaze_switches": 0,
            "incorrect_attention_switches": 0,
            "avg_dwell_s": None,
            "correct_speaker_gaze_proportion": None,
            "speaker_selection_accuracy": None,
            "switch_latency_avg_s": None,
            "unnecessary_silence_switches": 0,
            "unknown_hold_rate": None,
            "suppressed_switches": 0,
            "doa_uncertain_frames": 0,
            "verified_belief_frames": 0,
        }
    switches = [f for f in frames if f.switch]
    incorrect = [f for f in frames if f.incorrect_speaker_switch]
    # Holding/returning to intended addressee during silence is appropriate, not thrashing.
    silence_switches = [
        f
        for f in frames
        if f.switch
        and f.silence
        and not (
            f.addressee_id is not None and f.proposed_gaze_id == f.addressee_id and "addressee" in (f.reason or "")
        )
    ]
    scored = [
        f
        for f in frames
        if len(f.gt_speakers) == 1
        and f.verified_speaker_id is not None
        and f.proposed_gaze_id is not None
        and not f.switch_suppressed
    ]
    correct = [f for f in scored if f.proposed_gaze_id == f.gt_speakers[0]]
    # Broader proportion: whenever verified evidence exists.
    verified_frames = [f for f in frames if f.verified_speaker_id is not None and f.proposed_gaze_id is not None]
    verified_correct = [f for f in verified_frames if f.proposed_gaze_id == f.verified_speaker_id]
    unknown_frames = [
        f
        for f in frames
        if (f.silence or len(f.gt_speakers) != 1 or f.verified_speaker_id is None) and not f.believed_verified
    ]
    unknown_holds = [f for f in unknown_frames if f.unknown_speaker_hold or not f.switch]
    dwells = [f.dwell_s for f in switches]
    lats = switch_latencies or []
    return {
        "steps": len(frames),
        "gaze_switches": len(switches),
        "incorrect_attention_switches": len(incorrect),
        "avg_dwell_s": None if not dwells else round(sum(dwells) / len(dwells), 3),
        "correct_speaker_gaze_proportion": (
            None if not verified_frames else round(len(verified_correct) / len(verified_frames), 3)
        ),
        "speaker_selection_accuracy": (None if not scored else round(len(correct) / len(scored), 3)),
        "scored_verified_frames": len(scored),
        "switch_latency_avg_s": None if not lats else round(sum(lats) / len(lats), 3),
        "unnecessary_silence_switches": len(silence_switches),
        "unknown_hold_rate": (None if not unknown_frames else round(len(unknown_holds) / len(unknown_frames), 3)),
        "suppressed_switches": sum(1 for f in frames if f.switch_suppressed),
        "doa_uncertain_frames": sum(1 for f in frames if f.believed_source == "doa_uncertain"),
        "verified_belief_frames": sum(1 for f in frames if f.believed_verified),
        "final_proposed": frames[-1].proposed_gaze_id,
        "final_reason": frames[-1].reason,
    }


def run_scenario(name: str, dt: float = 0.1, seed: int = 7) -> dict[str, Any]:
    """Run scenario ``name`` to completion and return its metrics, timeline and frames."""
    sim = CrowdSimulator(dt=dt, seed=seed)
    sim.load(name, seed=seed)
    sim.run_all()
    return {
        "scenario": name,
        "seed": seed,
        "metrics": compute_metrics(sim.frames, switch_latencies=sim._switch_latencies),
        "timeline": sim.timeline(),
        "frames": [f.__dict__ for f in sim.frames],
    }


def run_all_scenarios(dt: float = 0.1, seed: int = 7) -> dict[str, Any]:
    """Run every scenario and return per-scenario results plus aggregate totals."""
    results = {name: run_scenario(name, dt=dt, seed=seed) for name in sorted(scenario_catalog())}
    totals: dict[str, Any] = {
        "seed": seed,
        "scenarios": len(results),
        "gaze_switches": sum(r["metrics"]["gaze_switches"] for r in results.values()),
        "incorrect_attention_switches": sum(r["metrics"]["incorrect_attention_switches"] for r in results.values()),
        "unnecessary_silence_switches": sum(r["metrics"]["unnecessary_silence_switches"] for r in results.values()),
        "speaker_selection_accuracy_mean": None,
        "correct_speaker_gaze_proportion_mean": None,
        "switch_latency_avg_s_mean": None,
        "unknown_hold_rate_mean": None,
    }

    def _mean(key: str) -> float | None:
        vals = [r["metrics"][key] for r in results.values() if r["metrics"].get(key) is not None]
        return None if not vals else round(sum(vals) / len(vals), 3)

    totals["speaker_selection_accuracy_mean"] = _mean("speaker_selection_accuracy")
    totals["correct_speaker_gaze_proportion_mean"] = _mean("correct_speaker_gaze_proportion")
    totals["switch_latency_avg_s_mean"] = _mean("switch_latency_avg_s")
    totals["unknown_hold_rate_mean"] = _mean("unknown_hold_rate")
    return {"totals": totals, "by_scenario": results}
