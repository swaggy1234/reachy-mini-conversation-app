"""Dashboard live transcript and gaze label (operator requests 2026-12-07)."""

from reachy_mini_conversation_app import live_transcript
from reachy_mini_conversation_app.people import _gaze_behavior_label


def test_words_show_while_speaking_then_become_a_line() -> None:
    """Partial words show while speaking and then become a finished line."""
    before = live_transcript.snapshot()["revision"]
    live_transcript.set_partial("user", "hey rea")
    live_transcript.set_partial("user", "hey reachy look")
    snap = live_transcript.snapshot()
    assert snap["partial"]["user"] == "hey reachy look" and snap["revision"] > before
    live_transcript.finish("user", "Hey Reachy, look who's here.")
    live_transcript.append_partial("assistant", "Let me ")
    live_transcript.append_partial("assistant", "see!")
    snap = live_transcript.snapshot()
    assert snap["partial"]["user"] == "" and snap["partial"]["assistant"] == "Let me see!"
    assert snap["lines"][-1] == {**snap["lines"][-1], "role": "user", "text": "Hey Reachy, look who's here."}
    live_transcript.finish("assistant", "Let me see!")
    assert live_transcript.snapshot()["lines"][-1]["role"] == "assistant"


def test_a_motion_fault_is_named_instead_of_gaze_idle() -> None:
    """A motion fault is named in the gaze label instead of showing idle."""
    label = _gaze_behavior_label(None, 1, None, fault="no_face_within_trial_envelope")
    assert "motion fault" in label and "no face within trial envelope" in label
    assert _gaze_behavior_label("tracking", 1, None) == "Individual gaze (one person)"
