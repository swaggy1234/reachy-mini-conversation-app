"""Replay one complete PARCS visit on the existing isolated crowd simulator."""

from __future__ import annotations
import json

from reachy_mini_conversation_app.parcs.host import InteractionOrchestrator
from reachy_mini_conversation_app.simulation.crowd_sim import SimEvent, CrowdSimulator


_LINES = {
    0.0: (
        "overview PARCS mission",
        "Welcome to PARCS Lab at Northeastern. We study how robots can work together to help people.",
    ),
    2.0: ("aging at home older adults", "One of our projects asks how an at-home display can support older adults."),
    5.0: (
        "multiple robots collaboration task handoffs",
        "We study how one robot can hand off an interaction to another, including how they communicate.",
    ),
    10.0: (
        "JOIN bimanual assistive robot arm paper",
        "JOIN looks at how a second robot can help an assistive arm with a task that takes two hands.",
    ),
    15.0: (
        "private donor pledge amount",
        "I don't have a source for that amount. The lab's official website is a good starting point for getting in touch.",
    ),
    18.0: (
        "public deployment checklist",
        "Back to the tour: the lab also helped develop a checklist for studying robots in real public settings.",
    ),
    20.0: (None, "Thanks for visiting PARCS Lab. It was good talking with you."),
}

_QUESTIONS = {
    4.9: "What are you working on with multiple robots?",
    9.9: "Can you give an example of two robots helping with one task?",
    14.9: "How much did a private donor pledge last week?",
}


def run_demo() -> list[dict[str, object]]:
    """Return a synchronized, reproducible event timeline without robot IO."""
    interaction = InteractionOrchestrator()
    crowd = CrowdSimulator(interaction=interaction)
    crowd.load("n3_turns", seed=7)
    crowd.events = [
        SimEvent(0, "spawn", {"n": 3, "named": False}),
        SimEvent(3.5, "speak", {"ids": [1], "mode": "voice"}),
        SimEvent(4.9, "speak", {"ids": [], "mode": "none"}),
        SimEvent(8.5, "speak", {"ids": [2], "mode": "voice"}),
        SimEvent(9.9, "speak", {"ids": [], "mode": "none"}),
        SimEvent(10.6, "hide", {"id": 2}),
        SimEvent(10.9, "show", {"id": 2}),
        SimEvent(11.0, "enter", {"id": 4, "x": 1130}),
        SimEvent(11.5, "leave", {"id": 4}),
        SimEvent(13.5, "speak", {"ids": [3], "mode": "voice"}),
        SimEvent(14.9, "speak", {"ids": [], "mode": "none"}),
        SimEvent(22, "end"),
    ]
    timeline: list[dict[str, object]] = []
    history_size = 0
    previous_gaze: tuple[object, ...] | None = None
    while not crowd.finished:
        now = round(crowd.t, 1)
        action = {0.0: "standard", 18.0: "resume", 20.0: "close", 21.5: "stop"}.get(now)
        if action is not None:
            interaction.control(action, now)
        if now in {3.5, 8.5, 13.5}:
            interaction.user_started(now)
        if now in _QUESTIONS:
            interaction.user_finished()
            interaction.question(_QUESTIONS[now], now)
        if now in _LINES:
            query, text = _LINES[now]
            if query is not None:
                interaction.retrieve(query, now)
            interaction.generated(text, now)
            interaction.audio_submitted(now, simulated=True)
        if now in {1.8, 7.0, 12.0, 17.0, 19.8}:
            interaction.audio_boundary(now, simulated=True)

        frame = crowd.tick()
        if frame is None:
            break
        state = interaction.snapshot()
        history = list(interaction.host.history)
        events = history[history_size:]
        history_size = len(history)
        gaze = {
            key: frame.social[key] for key in ("mode", "intent", "primary", "glance", "reason", "movement_eligible")
        }
        gaze["adapter_target"] = frame.group_selection["target"]
        gaze["adapter_reason"] = frame.group_selection["reason"]
        signature = tuple(gaze.values())
        if events or signature != previous_gaze or now in {11.0, 11.5}:
            timeline.append(
                {
                    "t": now,
                    "host_state": state["state"],
                    "playback": state["playback"],
                    "addressee": state["addressee"],
                    "retrieved_sources": state["sources"],
                    "events": events,
                    "gaze": gaze,
                    "input": {11.0: "passerby entered", 11.5: "passerby left"}.get(now),
                }
            )
            previous_gaze = signature
    return timeline


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
