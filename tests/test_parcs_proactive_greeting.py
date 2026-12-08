"""Hardware-free Face Insight arrival and realtime invitation regressions."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from reachy_mini_conversation_app.parcs.host import HostState, InteractionOrchestrator
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler


def observe(host, start, faces, count=5):
    """Feed the host repeated face observations 0.4 s apart."""
    for i in range(count):
        stamp = start + 0.4 * i
        host.observe_faces(stamp, stamp + 0.02, faces)


def dispatched(host, faces=None):
    """Reserve and dispatch a greeting for visible faces and return the offer."""
    faces = {1: None} if faces is None else faces
    observe(host, 1.0, faces)
    offer = host.reserve_greeting(2.65, audio_ready=True, conversation_idle=True)
    assert offer is not None
    assert host.dispatch_greeting(offer, 2.66, audio_ready=True)
    return offer


def listening(host, faces=None):
    """Dispatch a greeting, play it out and return the offer once a reply is awaited."""
    faces = {1: None} if faces is None else faces
    offer = dispatched(host, faces)
    host.audio_submitted(2.7, duration_s=1)
    host.output_finished(2.9)
    observe(host, 2.8, faces, count=3)
    assert host.shadow_status()["greeting"] == "pending"
    host.settle_playback(3.71)
    assert host.shadow_status()["greeting"] == "awaiting_reply"
    return offer


@pytest.mark.parametrize("reply", ["yes", "Sure", "yeah", "Tell me more", "What is it?"])
def test_visible_visitor_has_to_accept_after_the_invitation_plays(reply):
    """A visible visitor's acceptance counts only after the invitation has played."""
    host = InteractionOrchestrator()
    dispatched(host)
    assert host.question(reply, 2.68) is None
    assert host.snapshot()["state"] == HostState.WELCOME
    host.audio_submitted(2.7, duration_s=1)
    host.output_finished(2.9)
    observe(host, 2.8, {1: None}, count=3)
    host.settle_playback(3.69)
    assert host.shadow_status()["greeting"] == "pending"
    assert host.question(reply, 3.72)
    state = host.snapshot()
    assert (state["state"], state["topic"], state["planned_options"]) == (
        HostState.INTRO,
        "overview",
        ["multi-robot", "aging-in-place"],
    )
    assert state["addressee"] is None


def test_brief_passerby_does_not_trigger_a_greeting():
    """A brief passer-by does not trigger a greeting."""
    host = InteractionOrchestrator()
    observe(host, 1.0, {1: None}, count=3)
    assert host.reserve_greeting(1.85, audio_ready=True, conversation_idle=True) is None
    host.observe_faces(2.0, 2.02, {})
    assert host.reserve_greeting(2.05, audio_ready=True, conversation_idle=True) is None


@pytest.mark.parametrize("reply", ["no", "Not right now"])
def test_decline_is_acknowledged_and_starts_cooldown(reply):
    """A decline is acknowledged and starts a greeting cooldown."""
    host = InteractionOrchestrator()
    listening(host)
    assert host.question(reply, 3.8)
    assert host.snapshot()["intent"] == "proactive_decline"
    host.audio_submitted(3.9)
    host.output_finished(4)
    assert host.snapshot()["state"] == HostState.OFF
    observe(host, 5, {2: None})
    assert host.reserve_greeting(6.65, audio_ready=True, conversation_idle=True) is None
    observe(host, 50, {2: None})
    assert host.reserve_greeting(51.65, audio_ready=True, conversation_idle=True) is not None


def test_visitor_can_ask_a_different_question_without_starting_the_tour():
    """A visitor can ask a different question without starting the tour."""
    host = InteractionOrchestrator()
    listening(host)
    assert host.question("Where is the restroom?", 3.8) is False
    assert host.snapshot()["state"] == HostState.OFF
    assert host.shadow_status()["greeting"] is None
    assert host.question("What are these robots for?", 4.5)
    assert host.snapshot()["topic"] == "multi-robot"


def test_ambiguous_reply_gets_only_one_clarification():
    """An ambiguous reply gets only one clarification."""
    host = InteractionOrchestrator()
    listening(host)
    assert host.question("Maybe", 3.8)
    assert host.snapshot()["intent"] == "proactive_clarify"
    host.audio_submitted(4.0)
    host.observe_faces(4.0, 4.01, {1: None})
    host.output_finished(4.05)
    assert host.question("I'm not sure", 4.2) is None
    assert host.snapshot()["state"] == HostState.OFF


def test_a_second_visitor_does_not_restart_an_active_tour():
    """A second visitor does not restart an active tour."""
    host = InteractionOrchestrator()
    assert host.question("What is PARCS Lab?", 0)
    observe(host, 1, {1: None, 2: None})
    assert host.reserve_greeting(2.65, audio_ready=True, conversation_idle=True) is None
    assert host.snapshot()["state"] == HostState.INTRO


def test_arrival_offer_is_group_addressed_and_only_dispatched_once():
    """An arrival offer addresses the group and is dispatched only once."""
    host = InteractionOrchestrator()
    offer = dispatched(host, {1: 23, 2: 24})
    assert offer.tracks == (1, 2)
    assert host.snapshot()["audience"] == "group"
    assert host.snapshot()["addressee"] is None
    assert not host.dispatch_greeting(offer, 2.68, audio_ready=True)
    assert host.reserve_greeting(2.69, audio_ready=True, conversation_idle=True) is None


def test_departure_and_reappearance_do_not_repeat_the_same_greeting():
    """Leaving and reappearing does not repeat the same greeting."""
    host = InteractionOrchestrator()
    listening(host, {1: 23})
    host.observe_faces(3.8, 3.81, {})
    assert host.reserve_greeting(3.85, audio_ready=True, conversation_idle=True) is None
    assert host.shadow_status()["greeting"] == "awaiting_reply"
    observe(host, 4.0, {}, count=4)
    assert host.reserve_greeting(5.25, audio_ready=True, conversation_idle=True) is None
    assert host.shadow_status()["greeting"] is None
    observe(host, 60, {1: 23, 2: 23})
    assert host.reserve_greeting(61.65, audio_ready=True, conversation_idle=True) is None


def test_camera_freeze_or_reconnect_requires_fresh_continuous_frames():
    """After a camera freeze or reconnect, a greeting needs fresh continuous frames."""
    host = InteractionOrchestrator()
    observe(host, 1, {1: None})
    assert host.reserve_greeting(3.5, audio_ready=True, conversation_idle=True) is None
    host.clear_face_presence(4)
    host.observe_faces(3.9, 4.01, {1: None})  # Result from before the reconnect.
    observe(host, 4.1, {1: None}, count=3)
    assert host.reserve_greeting(4.95, audio_ready=True, conversation_idle=True) is None


def test_no_greeting_without_audio_or_while_conversation_is_busy():
    """No greeting is offered without audio or while the conversation is busy."""
    host = InteractionOrchestrator()
    observe(host, 1, {1: None})
    assert host.reserve_greeting(2.65, audio_ready=False, conversation_idle=True) is None
    assert host.reserve_greeting(2.65, audio_ready=True, conversation_idle=False) is None
    host.user_started(2.65, interrupt_playback=False)
    assert host.reserve_greeting(2.68, audio_ready=True, conversation_idle=True) is None


def test_interrupted_greeting_never_opens_an_obsolete_response_window():
    """An interrupted greeting never opens an obsolete response window."""
    host = InteractionOrchestrator()
    dispatched(host)
    host.audio_submitted(2.7, duration_s=3)
    assert host.media_interrupted(3)
    host.output_finished(3.1)
    host.settle_playback(7)
    assert host.snapshot()["state"] == HostState.OFF
    assert host.shadow_status()["greeting"] is None
    host.clear_face_presence(7)
    observe(host, 7.1, {1: None})
    assert host.reserve_greeting(9, audio_ready=True, conversation_idle=True) is None
    assert host.question("What is PARCS Lab?", 9.1)


@pytest.mark.asyncio
async def test_realtime_greeting_uses_existing_say_path_only_with_fresh_sdk_pcm(monkeypatch):
    """The realtime greeting uses the existing say path only with fresh SDK PCM."""
    host = InteractionOrchestrator()
    observe(host, 10, {1: None})
    robot = MagicMock()
    handler = HuggingFaceRealtimeHandler(ToolDependencies(robot, MagicMock(), parcs_host=host))
    handler.connection = MagicMock()
    monkeypatch.setattr("reachy_mini_conversation_app.huggingface_realtime.time.monotonic", lambda: 11.65)
    handler._refresh_people_instructions = AsyncMock(return_value=True)
    handler.say = AsyncMock()
    await handler._maybe_offer_parcs_tour()
    handler.say.assert_not_awaited()
    handler._last_sdk_mic_client, handler._last_sdk_mic_at = robot.media.audio, 11.6
    handler.note_sdk_playback(1.0)
    await handler._maybe_offer_parcs_tour()
    handler.say.assert_not_awaited()
    handler.note_sdk_playback_cleared()
    await handler._maybe_offer_parcs_tour()
    await handler._maybe_offer_parcs_tour()
    handler.say.assert_awaited_once()
    assert host.snapshot()["state"] == HostState.WELCOME


def test_present_but_turned_away_visitor_does_not_trigger_greeting():
    """A visitor who is present but turned away does not trigger a greeting."""
    host = InteractionOrchestrator()
    for i in range(5):
        stamp = 1 + i * 0.4
        host.observe_faces(stamp, stamp + 0.02, {1: None}, eligible=set())
    assert host.reserve_greeting(2.65, audio_ready=True, conversation_idle=True) is None
    observe(host, 2.8, {1: None})
    assert host.reserve_greeting(4.45, audio_ready=True, conversation_idle=True) is not None
