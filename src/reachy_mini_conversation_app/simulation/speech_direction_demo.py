"""Replay experimental direction, PARCS turns, and group gaze without hardware."""

from __future__ import annotations
import json
import math
from typing import Any
from dataclasses import asdict

import numpy as np

from reachy_mini_conversation_app.parcs.host import InteractionOrchestrator
from reachy_mini_conversation_app.simulation.crowd_sim import SimEvent, CrowdSimulator
from reachy_mini_conversation_app.attention.doa_history import DoAHistoryBuffer
from reachy_mini_conversation_app.attention.speech_direction import SpeechDirectionAdapter


_TURNS = {10: 1, 50: 2, 87: 3}
_QUESTIONS = {
    29: "What does PARCS Lab research?",
    70: "How do the robots hand off a task?",
    114: "What happens when an assistive robot needs help?",
}
_BEARINGS = {1: 0.62, 2: 0.0, 3: -0.62}
_ANSWERS = {
    30: "PARCS Lab studies robots working together.",
    71: "The lab studies coordination and handoffs.",
    115: "JOIN studies how a second robot can help with a two-handed task.",
}


def replay() -> list[dict[str, Any]]:
    """Run a synthetic three-visitor PARCS trace through the existing crowd policy."""
    host = InteractionOrchestrator()
    host.control("standard", 0)
    simulator = CrowdSimulator(interaction=host, direction_adapter=SpeechDirectionAdapter(reflect=True))
    simulator.load("n3_turns")
    simulator.events = [
        SimEvent(0, "spawn", {"n": 3}),
        SimEvent(9.9, "hide", {"id": 3}),
        SimEvent(10.3, "show", {"id": 3}),
        SimEvent(17, "end"),
    ]
    history = DoAHistoryBuffer()
    speaker: int | None = None
    rows = []
    for tick in range(171):
        now = tick / 10
        if tick in _TURNS:
            speaker = _TURNS[tick]
            host.user_started(now)
        if tick in _QUESTIONS:
            host.user_finished()
            host.question(_QUESTIONS[tick], now)
            speaker = None
        if tick in _ANSWERS:
            host.retrieve("multiple robots handoffs" if tick != 115 else "JOIN bimanual assistive arm", now)
            host.generated(_ANSWERS[tick], now)
            host.audio_submitted(now, simulated=True)
        if tick in {47, 119}:
            host.audio_boundary(now, simulated=True)

        overlapping = 120 <= tick < 129
        offscreen = 138 <= tick < 151
        speaking = host.snapshot()["playback"] == "submitted"
        head = 0.22 * math.sin(now)
        c, s = math.cos(head), math.sin(head)
        pose = np.eye(4)
        pose[:2, :2] = [[c, -s], [s, c]]
        yaw = 1.28 if offscreen else _BEARINGS.get(speaker, 0.0)  # type: ignore[arg-type]  # a None speaker deliberately misses and yields 0.0
        if tick == 23:
            yaw = -0.7
        # Raw firmware convention is mirrored in this synthetic fixture.
        history.push(
            angle_rad=math.pi / 2 + yaw - head,
            speech_detected=(speaker is not None or speaking or offscreen) and tick % 4 == 0,
            status="LIVE",
            mono_ts=now,
        )
        proposal = simulator.observe_direction(
            history.samples_in_window(now - 0.9, now),
            pose,
            {k: v for k, v in _BEARINGS.items() if not (k == 3 and 99 <= tick < 103)},
            vad=speaker is not None or overlapping or offscreen or speaking,
            speech_started=max((t / 10 for t in _TURNS if t <= tick), default=0.0) if speaker else None,
            assistant_speaking=speaking,
            overlapping=overlapping,
        )
        frame = simulator.tick()
        if frame is None:
            break
        rows.append(
            {
                "t": now,
                "speaker_fixture": speaker,
                "answer": _ANSWERS.get(tick),
                "interruption": tick == 87,
                "occlusion": 99 <= tick < 103,
                "jump": tick == 23,
                "overlapping": overlapping,
                "offscreen": offscreen,
                "assistant_speaking": speaking,
                "head_yaw_rad": head,
                "raw_doa_rad": math.pi / 2 + yaw - head,
                "legacy_gaze": frame.proposed_gaze_id,
                "group_gaze": frame.group_selection["target"],
                "detected_speaker": frame.detected_speaker_id,
                "direction": asdict(proposal),
                "host": host.snapshot()["state"],
                "addressee": host.snapshot()["addressee"],
                "gaze": frame.social,
            }
        )
    return rows


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
