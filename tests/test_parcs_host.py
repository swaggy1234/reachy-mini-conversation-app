"""Hardware-free source, playback, and full-visit checks."""

from unittest.mock import MagicMock

import pytest

from reachy_mini_conversation_app.tools import core_tools
from reachy_mini_conversation_app.parcs.host import HostState, InteractionOrchestrator, host_enabled
from reachy_mini_conversation_app.parcs.knowledge import load_index
from reachy_mini_conversation_app.tools.parcs_lookup import PARCSLookup
from reachy_mini_conversation_app.multiparty_attention import SpeakerEvidence
from reachy_mini_conversation_app.simulation.parcs_demo import run_demo


def test_index_retrieves_linked_research_and_abstains_on_private_facts() -> None:
    """Answers have exact links and weak queries can yield no passage."""
    index = load_index()
    assert index.search("Who is the principal investigator?")[0].id == "team"
    assert index.search("Second robot bimanual assistive arm")[0].url == "https://arxiv.org/abs/2606.11151"
    assert index.search("private donor pledge amount") == ()


def test_audio_handoff_controls_progress_and_interruption() -> None:
    """Text does not start playback, and interrupted segments do not count."""
    host = InteractionOrchestrator()
    assert host.control("detailed", 0)
    host.retrieve("overview mission", 0)
    host.generated("Welcome to the lab", 0)
    assert host.snapshot()["progress"] == []
    host.audio_boundary(0.1)
    assert host.snapshot()["playback"] == "queued"
    host.audio_submitted(0.2)
    host.user_started(0.3)
    host.audio_boundary(0.4)
    assert host.snapshot()["state"] == HostState.INTERRUPTED
    assert host.snapshot()["progress"] == []
    assert host.control("resume", 1)
    host.audio_submitted(1.1)
    host.audio_boundary(1.5)
    assert host.snapshot()["progress"] == ["overview"]


def test_doa_alone_cannot_become_a_host_addressee() -> None:
    """Only the existing supported speaker evidence can link a question to a track."""
    host = InteractionOrchestrator()
    host.control("short", 0)
    host.user_started(1)
    host.attention(SpeakerEvidence(2, "doa_uncertain", 0.99, True), now=1.2, speech_active=True)
    host.user_finished()
    host.question("Who leads the lab?", 1.3)
    assert host.snapshot()["addressee"] is None


@pytest.mark.asyncio
async def test_hf_tool_is_opt_in_and_returns_cited_passages(monkeypatch: pytest.MonkeyPatch) -> None:
    """The conversation tool uses the controller's local index with host motion tools blocked."""
    monkeypatch.delenv("REACHY_MINI_PARCS_HOST", raising=False)
    assert not host_enabled()
    deps = core_tools.ToolDependencies(MagicMock(), MagicMock())
    assert (await PARCSLookup()(deps, query="principal investigator"))["status"] == "host_inactive_or_empty_query"
    host = InteractionOrchestrator()
    host.control("short", 0)
    deps.parcs_host = host
    result = await PARCSLookup()(deps, query="principal investigator")
    assert result["status"] == "grounded"
    assert "unavailable" in (await core_tools.dispatch_tool_call("dance", "{}", deps))["error"]


def test_three_visitor_demo_replays_in_shadow() -> None:
    """Questions, excerpts, barge-in, gaze and operator stop share a timeline."""
    rows = run_demo()
    assert rows == run_demo()
    assert all(not row["gaze"]["movement_eligible"] for row in rows)
    answers = [row for row in rows if row["t"] in {5.0, 10.0, 15.0}]
    assert [(row["addressee"], row["gaze"]["primary"]) for row in answers] == [(1, 1), (2, 2), (3, 3)]
    assert answers[-1]["retrieved_sources"] == []
    assert any(event["event"] == "interruption" for row in rows for event in row["events"])
    assert any(row["gaze"]["reason"] == "engaged_participant_at_topic_boundary" for row in rows)
    assert all(row["gaze"]["glance"] is None for row in rows if row["input"])
    assert rows[-1]["host_state"] == "stopped"


@pytest.mark.asyncio
async def test_console_feeds_host_on_real_player_submission() -> None:
    """A queued audio marker cannot start playback, while a player handoff can."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import numpy as np

    from reachy_mini_conversation_app.console import LocalStream
    from reachy_mini_conversation_app.streaming import AdditionalOutputs

    host = InteractionOrchestrator()
    host.control("short", 0)
    host.retrieve("overview mission", 0)
    handler = MagicMock()
    people = MagicMock()
    handler.deps = SimpleNamespace(parcs_host=host, people=people)
    robot = MagicMock()
    stream = LocalStream(handler, robot)
    frames = iter(
        [
            AdditionalOutputs({"parcs_audio_boundary": True}),
            (16000, np.ones(16000, dtype=np.int16)),
            AdditionalOutputs({"parcs_audio_boundary": True}),
        ]
    )

    async def emit():
        output = next(frames)
        if isinstance(output, AdditionalOutputs) and robot.media.push_audio_sample.called:
            stream._stop_event.set()
        return output

    handler.emit = AsyncMock(side_effect=emit)
    await stream.play_loop()
    robot.media.push_audio_sample.assert_called_once()
    people.note_direction_audio_submitted.assert_called_once_with(1.0)
    assert host.snapshot()["progress"] == []
    host.settle_playback(host.host.playout_until)
    assert host.snapshot()["progress"] == ["overview"]
    signals = [event.get("signal") for event in host.host.history if "signal" in event]
    assert signals == ["player_submission", "estimated_player_drain"]


@pytest.mark.parametrize(
    ("text", "intent", "topic"),
    [
        ("Hey Reachy, tell me about PARCS Lab", "overview", "overview"),
        ("What do you guys do here?", "overview", "overview"),
        ("What are you working on?", "overview", "overview"),
        ("I'd like to learn about this lab.", "overview", "overview"),
        ("Tell me about the robots", "topic", "multi-robot"),
        ("Hi Reachy!", "greeting", "overview"),
        ("What does the lab build for older adults?", "topic", "aging-in-place"),
    ],
)
def test_voice_activation_routes_from_idle(text, intent, topic):
    """Voice activation from idle routes to the expected intent, topic and addressee."""
    host = InteractionOrchestrator()
    host.user_started(1)
    host.attention(SpeakerEvidence(1, "verified", 0.9, True), now=1.2, speech_active=True)
    host.user_finished()
    assert host.question(text, 1.3)
    state = host.snapshot()
    assert (state["intent"], state["topic"], state["addressee"]) == (intent, topic, 1)
    assert len(state["planned_options"]) == 2
    assert state["options"] == []


def _finish_tour_segment(host, now, query):
    assert host.retrieve(query, now)["status"] == "grounded"
    host.generated("Fixture output", now + 0.1)
    host.audio_submitted(now + 0.2, duration_s=2)
    host.output_finished(now + 0.3)
    host.settle_playback(now + 2.3)


def test_guided_choices_remember_topic_and_allow_natural_switches():
    """Guided choices remember the topic and allow natural topic switches."""
    host = InteractionOrchestrator()
    assert host.question("Can you give me a tour?", 1)
    _finish_tour_segment(host, 2, "overview mission")
    assert host.snapshot()["state"] == HostState.FOLLOW_UP
    assert host.snapshot()["options"] == ["multi-robot", "aging-in-place"]
    assert host.question("The second one", 5)
    assert host.snapshot()["topic"] == "aging-in-place"
    _finish_tour_segment(host, 6, "the second one")
    assert host.question("Tell me more", 9)
    assert host.snapshot()["intent"] == "deepen"
    assert host.snapshot()["topic"] == "aging-in-place"
    assert host.question("What about the other one?", 10)
    assert host.snapshot()["topic"] == "multi-robot"
    assert host.snapshot()["previous_topic"] == "aging-in-place"
    assert host.question("How do people perceive robots with different identities?", 11)
    assert host.snapshot()["topic"] == "perception"
    _finish_tour_segment(host, 12, "human perception robot identities bodies")
    assert host.question("Can we go back to the robots working together?", 15)
    assert host.snapshot()["topic"] == "multi-robot"
    assert host.snapshot()["planned_options"] == []


@pytest.mark.parametrize("decline", ["No thanks", "Thanks, that’s enough", "Thanks for the tour", "Stop"])
def test_tour_waits_during_silence_and_decline_wraps_up(decline):
    """The tour waits through silence and a decline wraps it up."""
    host = InteractionOrchestrator()
    assert host.question("Hi Reachy", 1)
    _finish_tour_segment(host, 2, "overview mission")
    before = host.snapshot()
    host.settle_playback(80)
    assert host.snapshot() == before
    assert host.question(decline, 81)
    assert host.snapshot()["state"] == HostState.CLOSING
    assert host.snapshot()["planned_options"] == []
    host.audio_submitted(82, duration_s=1)
    host.output_finished(82)
    host.settle_playback(83)
    assert host.stopped


def test_turn_at_end_of_intro_uses_choices_once_the_player_drains():
    """A turn at the end of the intro uses the choices once the player drains."""
    host = InteractionOrchestrator()
    host.question("What is PARCS Lab?", 1)
    host.retrieve("overview mission", 1.1)
    host.audio_submitted(2, duration_s=3)
    host.output_finished(2.1)
    host.settle_playback(4.99)
    assert host.snapshot()["options"] == []
    assert host.question("The first one", 5)
    assert host.snapshot()["topic"] == "multi-robot"
    assert host.snapshot()["progress"] == ["overview"]


def test_media_interruption_does_not_complete_a_partial_segment():
    """A media interruption does not complete a partially played segment."""
    from reachy_mini_conversation_app.parcs.host import host_instructions

    host = InteractionOrchestrator()
    host.question("What is PARCS Lab?", 1)
    host.retrieve("overview mission", 1.1)
    host.host.addressee, host.host.audience = 7, "person"
    host.audio_submitted(2, duration_s=4)
    host.output_finished(2.1)
    assert host.media_interrupted(3)
    host.settle_playback(10)
    assert host.snapshot()["state"] == HostState.INTERRUPTED
    assert host.snapshot()["progress"] == host.snapshot()["options"] == []
    assert host.snapshot()["addressee"] == 7
    assert "previous answer was cut off" not in host_instructions(host)
    assert host.question("Please continue", 11)
    assert host.snapshot()["state"] == HostState.RESUMING
    assert host.snapshot()["addressee"] == 7
    assert "previous answer was cut off" in host_instructions(host)


@pytest.mark.asyncio
async def test_sdk_player_replacement_drops_partial_tour_and_allows_resume():
    """Replacing the SDK player drops the partial tour segment and allows a resume."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import numpy as np

    from reachy_mini_conversation_app.console import LocalStream
    from reachy_mini_conversation_app.streaming import AdditionalOutputs

    host = InteractionOrchestrator()
    host.question("What is PARCS Lab?", 1)
    assert host.retrieve("What is PARCS Lab?", 1.1)["status"] == "grounded"
    handler = MagicMock()
    handler.deps = SimpleNamespace(parcs_host=host, people=None)
    handler.stop_parcs_response = AsyncMock()
    robot = MagicMock()
    stream = LocalStream(handler, robot)
    calls = 0

    async def emit():
        nonlocal calls
        calls += 1
        if calls == 1:
            return 16000, np.ones(16000, dtype=np.int16)
        robot.media.audio = object()
        stream._stop_event.set()
        return AdditionalOutputs({"parcs_audio_boundary": True})

    handler.emit = AsyncMock(side_effect=emit)
    await stream.play_loop()
    robot.media.push_audio_sample.assert_called_once()
    handler.stop_parcs_response.assert_awaited_once()
    state = host.snapshot()
    assert state["state"] == HostState.INTERRUPTED
    assert state["progress"] == state["options"] == []
    assert host.question("Please continue", 10)
    assert host.snapshot()["state"] == HostState.RESUMING


def test_realtime_tool_can_activate_a_grounded_unfamiliar_request():
    """The realtime tool can activate the tour for a grounded unfamiliar request."""
    host = InteractionOrchestrator()
    assert not host.question("Could you show us around?", 1)
    assert host.retrieve("overview mission", 1.1)["status"] == "host_inactive"
    assert host.retrieve("overview mission", 1.2, start_visit=True)["status"] == "grounded"
    assert host.snapshot()["state"] == HostState.INTRO


def test_three_visitor_topics_and_addressee_are_independent():
    """Topics and addressees of three visitors are tracked independently."""
    host = InteractionOrchestrator()
    for t, track, text, topic in (
        (1, 1, "Tell me about robot handoffs", "multi-robot"),
        (2, 2, "Hey Reachy, what about assistive technology?", "aging-in-place"),
        (3, 3, "How do people perceive robot identities?", "perception"),
        (4, 1, "Can we go back to robots working together?", "multi-robot"),
    ):
        host.user_started(t, interrupt_playback=False)
        host.attention(SpeakerEvidence(track, "verified", 0.95, True), now=t + 0.1, speech_active=True)
        host.user_finished()
        assert host.question(text, t + 0.2)
        assert host.snapshot()["addressee"] == track
        assert host.snapshot()["topic"] == topic
    host.user_started(5, interrupt_playback=False)
    host.user_finished()
    host.question("Tell me more", 5.2)
    assert host.snapshot()["audience"] == "group"
    assert host.snapshot()["addressee"] is None


def test_continue_returns_to_topic_interrupted_before_a_new_visitor_question():
    """Continue returns to the topic interrupted before a new visitor's question."""
    host = InteractionOrchestrator()
    host.question("Tell me about robot handoffs", 1)
    host.retrieve("multi robot coordination handoffs", 1.1)
    host.audio_submitted(2, duration_s=4)
    host.user_started(3)
    host.user_finished()
    host.question("What about assistive technology?", 3.1)
    _finish_tour_segment(host, 4, "older adults home sensors display")
    assert host.snapshot()["topic"] == "aging-in-place"
    host.question("Please continue", 7)
    assert host.snapshot()["topic"] == "multi-robot"
    assert host.snapshot()["state"] == HostState.RESUMING


def test_cohost_request_addresses_the_group_not_the_person_who_asked() -> None:
    """A co-host request addresses the group, not the person who asked."""
    from reachy_mini_conversation_app.parcs.host import host_instructions
    from reachy_mini_conversation_app.parcs.tour_intent import addresses_audience

    assert addresses_audience("Can you tell them a little about the PARCS lab?")
    assert addresses_audience("Reachy, explain to the visitors what you do")
    assert addresses_audience("Do you mind telling them about the parks lab over there?")  # 2026-12-06 live
    assert addresses_audience("could you give them a quick intro")
    assert not addresses_audience("Tell me about the PARCS lab")
    host = InteractionOrchestrator()
    host.question("Can you tell them a little about the PARCS lab?", 1.0)
    state = host.snapshot()
    assert state["audience"] == "group" and state["addressee"] is None and state["cohost_request"]
    assert "co-host" in host_instructions(host)


def test_misheard_lab_name_routes_as_parcs() -> None:
    """Misheard lab names route as PARCS."""
    from reachy_mini_conversation_app.parcs.tour_intent import words, addresses_audience

    assert "parcs lab" in words("Hey Richie, what's the park slide?")
    assert "parcs lab" in words("tell me about the parks lab")
    assert addresses_audience("can you tell them about the parts lab")
    assert words("I went to the park yesterday") == "i went to the park yesterday"
