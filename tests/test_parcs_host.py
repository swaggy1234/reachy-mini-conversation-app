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
    handler.deps = SimpleNamespace(parcs_host=host)
    robot = MagicMock()
    stream = LocalStream(handler, robot)
    frames = iter(
        [
            AdditionalOutputs({"parcs_audio_boundary": True}),
            (16000, np.ones(160, dtype=np.int16)),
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
    assert host.snapshot()["progress"] == ["overview"]
    signals = [event.get("signal") for event in host.host.history if "signal" in event]
    assert signals == ["player_submission", "last_buffer_submitted"]
