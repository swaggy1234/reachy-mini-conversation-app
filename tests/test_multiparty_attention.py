"""Hardware-free multiparty attention policy tests (no motors / no camera)."""

from __future__ import annotations

import pytest

from reachy_mini_conversation_app.multiparty_attention import (
    VisiblePerson,
    MultipartyAttentionPolicy,
    build_speaker_evidence,
    multiparty_attention_enabled,
)


def _p(tid: int, x: float = 100.0, area: float = 10000.0, name: str | None = None) -> VisiblePerson:
    return VisiblePerson(
        track_id=tid,
        center_xy=(x, 360.0),
        box_area=area,
        identity_name=name,
        observation_age_s=0.05,
    )


@pytest.fixture
def policy() -> MultipartyAttentionPolicy:
    """Return a fresh multiparty attention policy."""
    return MultipartyAttentionPolicy()


def test_flag_defaults_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Multiparty attention is disabled unless its env var is set."""
    monkeypatch.delenv("REACHY_MINI_MULTIPARTY_ATTENTION", raising=False)
    assert multiparty_attention_enabled() is False
    monkeypatch.setenv("REACHY_MINI_MULTIPARTY_ATTENTION", "1")
    assert multiparty_attention_enabled() is True


def test_zero_people(policy: MultipartyAttentionPolicy) -> None:
    """With nobody in view the policy proposes no gaze target."""
    d = policy.decide(
        people=[],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=False,
            visible_count=0,
        ),
        conversation_state="IDLE",
        addressee_id=None,
        previous_gaze_id=None,
        now=1.0,
    )
    assert d.gaze_track_id is None
    assert d.visible_count == 0
    assert d.reason == "zero_people_idle"


def test_one_person_passthrough_unchanged(policy: MultipartyAttentionPolicy) -> None:
    """A single person passes through unchanged."""
    d = policy.decide(
        people=[_p(7, x=640)],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=7,
            speech_active=True,
            visible_count=1,
        ),
        conversation_state="LISTENING",
        addressee_id=None,
        previous_gaze_id=None,
        now=1.0,
    )
    assert d.gaze_track_id == 7
    assert d.reason == "single_person_passthrough"
    assert d.hold is True


def test_two_people_doa_does_not_force_switch(policy: MultipartyAttentionPolicy) -> None:
    """With two people, an unconfident DoA does not force a gaze switch."""
    # Establish gaze on person 1.
    policy.decide(
        people=[_p(1, x=400), _p(2, x=800, area=50000)],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=False,
            visible_count=2,
        ),
        conversation_state="IDLE",
        addressee_id=1,
        previous_gaze_id=1,
        now=10.0,
    )
    # Noisy DoA claims person 2 (also larger face) — must not force switch.
    d = policy.decide(
        people=[_p(1, x=400), _p(2, x=800, area=90000)],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=2,
            doa_confident=True,
            sole_visible_id=None,
            speech_active=True,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=10.2,
    )
    assert d.gaze_track_id == 1
    assert d.speaker_source == "doa_uncertain"
    assert d.switch_suppressed or "doa" in d.reason or "addressee" in d.reason or "ambiguous" in d.reason


def test_two_people_voice_can_switch_after_dwell(policy: MultipartyAttentionPolicy) -> None:
    """With two people, a voice match can switch the gaze after the dwell."""
    policy.decide(
        people=[_p(1), _p(2)],
        speaker=build_speaker_evidence(
            voice_track_id=1,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=20.0,
    )
    d = policy.decide(
        people=[_p(1), _p(2)],
        speaker=build_speaker_evidence(
            voice_track_id=2,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=20.0 + policy.config.speaker_switch_dwell_s + 0.05,
    )
    assert d.gaze_track_id == 2
    assert d.reason == "listening_verified_speaker"


def test_silent_listener_larger_does_not_steal_gaze(policy: MultipartyAttentionPolicy) -> None:
    """A larger silent listener does not steal the gaze."""
    policy.decide(
        people=[_p(1, area=8000), _p(2, area=8000)],
        speaker=build_speaker_evidence(
            voice_track_id=1,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=30.0,
    )
    d = policy.decide(
        people=[_p(1, area=5000), _p(2, area=80000)],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=31.5,
    )
    assert d.gaze_track_id == 1


def test_speaking_looks_at_addressee_not_last_doa(policy: MultipartyAttentionPolicy) -> None:
    """While speaking, the robot looks at the addressee rather than the last DoA."""
    # Seed prior gaze, then allow short addressee-switch dwell.
    policy.decide(
        people=[_p(1), _p(2), _p(3)],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=False,
            visible_count=3,
        ),
        conversation_state="IDLE",
        addressee_id=1,
        previous_gaze_id=1,
        now=40.0,
    )
    d = policy.decide(
        people=[_p(1), _p(2), _p(3)],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=3,
            doa_confident=True,
            sole_visible_id=None,
            speech_active=True,
            visible_count=3,
        ),
        conversation_state="SPEAKING",
        addressee_id=2,
        previous_gaze_id=1,
        now=40.0 + policy.config.speaker_switch_dwell_s + 0.05,
        responding=True,
    )
    assert d.gaze_track_id == 2
    assert d.reason == "speaking_addressee"


def test_four_people_stable_hold_without_verified_speaker(
    policy: MultipartyAttentionPolicy,
) -> None:
    """Four people without a verified speaker hold a stable gaze."""
    policy.decide(
        people=[_p(1, x=100), _p(2, x=300), _p(3, x=500), _p(4, x=700)],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=False,
            visible_count=4,
        ),
        conversation_state="IDLE",
        addressee_id=2,
        previous_gaze_id=2,
        now=50.0,
    )
    d = policy.decide(
        people=[_p(1, x=100), _p(2, x=300), _p(3, x=500), _p(4, x=700)],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=4,
            doa_confident=True,
            sole_visible_id=None,
            speech_active=True,
            visible_count=4,
        ),
        conversation_state="IDLE",
        addressee_id=2,
        previous_gaze_id=2,
        now=50.3,
    )
    assert d.gaze_track_id == 2


def test_ambiguous_speaker_holds(policy: MultipartyAttentionPolicy) -> None:
    """An ambiguous speaker holds the current gaze."""
    policy.decide(
        people=[_p(1), _p(2)],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=False,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=60.0,
    )
    d = policy.decide(
        people=[_p(1), _p(2)],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=61.0,
    )
    assert d.gaze_track_id == 1
    assert "ambiguous" in d.reason or "addressee" in d.reason


def test_dwell_blocks_rapid_voice_flip(policy: MultipartyAttentionPolicy) -> None:
    """The dwell blocks a rapid voice flip."""
    policy.decide(
        people=[_p(1), _p(2)],
        speaker=build_speaker_evidence(
            voice_track_id=1,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=70.0,
    )
    d = policy.decide(
        people=[_p(1), _p(2)],
        speaker=build_speaker_evidence(
            voice_track_id=2,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=70.1,
    )
    assert d.gaze_track_id == 1
    assert d.switch_suppressed is True


def test_three_people_turn_taking_voice(policy: MultipartyAttentionPolicy) -> None:
    """Voice evidence drives turn-taking among three people."""
    people = [_p(1), _p(2), _p(3)]
    policy.decide(
        people=people,
        speaker=build_speaker_evidence(
            voice_track_id=1,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=3,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=80.0,
    )
    d = policy.decide(
        people=people,
        speaker=build_speaker_evidence(
            voice_track_id=3,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=3,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=80.0 + policy.config.speaker_switch_dwell_s + 0.1,
    )
    assert d.gaze_track_id == 3


def test_new_person_enters_does_not_steal_without_evidence(
    policy: MultipartyAttentionPolicy,
) -> None:
    """A newly entering person does not steal the gaze without evidence."""
    policy.decide(
        people=[_p(1), _p(2)],
        speaker=build_speaker_evidence(
            voice_track_id=1,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=90.0,
    )
    d = policy.decide(
        people=[_p(1), _p(2), _p(99, x=50, area=200000)],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=3,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=91.0,
    )
    assert d.gaze_track_id == 1
    assert 99 in d.eligible_ids


def test_speaker_leaves_holds_or_reseeds(policy: MultipartyAttentionPolicy) -> None:
    """When the speaker leaves, the policy holds or reseeds its target."""
    policy.decide(
        people=[_p(1), _p(2)],
        speaker=build_speaker_evidence(
            voice_track_id=1,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=100.0,
    )
    d = policy.decide(
        people=[_p(2)],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=2,
            speech_active=False,
            visible_count=1,
        ),
        conversation_state="IDLE",
        addressee_id=None,
        previous_gaze_id=1,
        now=101.0,
    )
    assert d.gaze_track_id == 2
    assert d.reason == "single_person_passthrough"


def test_crossing_people_keeps_track_ids(policy: MultipartyAttentionPolicy) -> None:
    """Physical track IDs, not positions, drive continuity."""
    policy.decide(
        people=[_p(1, x=200), _p(2, x=800)],
        speaker=build_speaker_evidence(
            voice_track_id=1,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=110.0,
    )
    d = policy.decide(
        people=[_p(1, x=800), _p(2, x=200)],
        speaker=build_speaker_evidence(
            voice_track_id=1,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=110.5,
    )
    assert d.gaze_track_id == 1


def test_brief_dropout_stale_filtered(policy: MultipartyAttentionPolicy) -> None:
    """A brief track dropout is filtered as stale."""
    policy.decide(
        people=[_p(1), _p(2)],
        speaker=build_speaker_evidence(
            voice_track_id=1,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=120.0,
    )
    stale = VisiblePerson(
        track_id=2,
        center_xy=(800.0, 360.0),
        box_area=10000.0,
        observation_age_s=2.0,
    )
    d = policy.decide(
        people=[_p(1), stale],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=1,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=120.2,
    )
    assert d.gaze_track_id == 1
    assert d.visible_count == 1


def test_group_directed_response_holds(policy: MultipartyAttentionPolicy) -> None:
    """A group-directed response holds the gaze."""
    d = policy.decide(
        people=[_p(1), _p(2), _p(3), _p(4)],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=False,
            visible_count=4,
        ),
        conversation_state="SPEAKING",
        addressee_id=None,
        previous_gaze_id=2,
        now=130.0,
        responding=True,
        audience="group",
    )
    assert d.gaze_track_id == 2
    assert "group" in d.reason


def test_unknown_participants_are_eligible(policy: MultipartyAttentionPolicy) -> None:
    """Unknown participants are eligible gaze targets."""
    d = policy.decide(
        people=[_p(5, name=None), _p(6, name=None)],
        speaker=build_speaker_evidence(
            voice_track_id=None,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=False,
            visible_count=2,
        ),
        conversation_state="IDLE",
        addressee_id=5,
        previous_gaze_id=5,
        now=140.0,
    )
    assert d.gaze_track_id == 5
    assert set(d.eligible_ids) == {5, 6}
    assert all(row["identity"] is None for row in d.per_person)


def test_evidence_adapter_prefers_voice_over_doa() -> None:
    """The evidence adapter prefers voice over DoA."""
    e = build_speaker_evidence(
        voice_track_id=1,
        doa_track_id=2,
        doa_confident=True,
        sole_visible_id=None,
        speech_active=True,
        visible_count=2,
    )
    assert e.source == "voice"
    assert e.track_id == 1


def test_dryrun_log_records_actual_vs_proposed(tmp_path, policy: MultipartyAttentionPolicy) -> None:
    """The dry-run log records actual versus proposed gaze."""
    from reachy_mini_conversation_app.multiparty_attention import AttentionDryRunLog

    log = AttentionDryRunLog(export_path=tmp_path / "decisions.jsonl")
    d1 = policy.decide(
        people=[_p(1), _p(2)],
        speaker=build_speaker_evidence(
            voice_track_id=1,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=1.0,
    )
    log.record(decision=d1, actual_gaze_id=1, people=[_p(1), _p(2)], now=1.0, frame_id=1)
    d2 = policy.decide(
        people=[_p(1), _p(2)],
        speaker=build_speaker_evidence(
            voice_track_id=2,
            doa_track_id=None,
            doa_confident=False,
            sole_visible_id=None,
            speech_active=True,
            visible_count=2,
        ),
        conversation_state="LISTENING",
        addressee_id=1,
        previous_gaze_id=1,
        now=1.0 + policy.config.speaker_switch_dwell_s + 0.1,
    )
    log.record(
        decision=d2,
        actual_gaze_id=1,
        people=[_p(1), _p(2)],
        now=2.0,
        frame_id=2,
        observation_latency_ms=80.0,
    )
    events = log.recent()
    assert len(events) >= 2
    assert events[-1]["proposed_gaze_track_id"] == 2
    assert events[-1]["actual_gaze_track_id"] == 1
    assert events[-1]["evidence_source"] == "voice"
    assert events[-1]["speaker_verified"] is True
    metrics = log.metrics_snapshot()
    assert metrics["proposed_switch_count"] >= 1
    assert (tmp_path / "decisions.jsonl").is_file()
