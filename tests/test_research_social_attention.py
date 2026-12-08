from reachy_mini_conversation_app.multiparty_attention import VisiblePerson, SpeakerEvidence
from reachy_mini_conversation_app.simulation.crowd_sim import run_scenario
from reachy_mini_conversation_app.attention.social_attention import Role, SocialConfig, SocialAttentionPolicy


def _step(policy, tick, ids=(1, 2), speaker=None, source="voice", **kwargs):
    return policy.advance(
        now=tick / 5,
        people=[VisiblePerson(track_id, (0, 0), 100) for track_id in ids],
        speaker=SpeakerEvidence(speaker, source if speaker is not None else "none", 1.0, True),
        speech_active=speaker is not None,
        **kwargs,
    )


def test_supported_turns_and_ambiguous_audio():
    """Retain the partner until a new speaker has persistent support."""
    policy = SocialAttentionPolicy()
    for tick in range(21):
        decision = _step(policy, tick, speaker=1)
    assert decision.primary == 1
    assert [person.role for person in decision.people] == [Role.SPEAKER, Role.BYSTANDER]
    for tick in range(21, 31):
        decision = _step(policy, tick, speaker=2, source="doa_uncertain")
        assert decision.primary == 1 and decision.mode == "uncertain"
    for tick in range(31, 34):
        assert _step(policy, tick, speaker=2).primary == 1
    assert _step(policy, 34, speaker=2).primary == 2


def test_arrival_glance_returns_and_passerby_is_ignored():
    """Acknowledge a stable arrival without moving the primary role."""
    policy = SocialAttentionPolicy(SocialConfig(glances=True))
    decisions = []
    for tick in range(41):
        ids = (1, 2) + ((3,) if tick >= 20 else ()) + ((4,) if 20 <= tick < 23 else ())
        decisions.append(_step(policy, tick, ids, speaker=1))
    glances = [decision.glance for decision in decisions if decision.glance is not None]
    assert glances == [3, 3, 3]
    assert all(decision.primary == 1 for decision in decisions[10:])
    assert decisions[-1].glance is None


def test_occlusion_and_busy_explicit_target():
    """Keep identity through occlusion and defer while motion is busy."""
    policy = SocialAttentionPolicy()
    for tick in range(20):
        _step(policy, tick, speaker=1)
    assert _step(policy, 20, (2,), speaker=2).mode == "temporary_face_loss"
    assert _step(policy, 21, speaker=1).primary == 1
    assert _step(policy, 22, speaker=1, explicit_target=2, motion_busy=True).primary == 1
    assert _step(policy, 23, speaker=1, explicit_target=2).primary == 2


def test_single_track_bursts_and_offscreen_requests_stay_dry_run():
    """Coalesce duplicate snapshots and keep offscreen proposals in shadow."""
    policy = SocialAttentionPolicy()
    for tick in range(6):
        decision = _step(policy, tick, (1,))
    assert decision.primary == 1
    assert _step(policy, 5, (2,)) is decision
    assert _step(policy, 4, (2,)) is decision
    assert decision.glance is None and decision.backchannel is None
    offscreen = _step(policy, 6, (1,), offscreen_request=True)
    assert offscreen.primary == 1 and offscreen.intent == "listen_offscreen"
    assert not offscreen.movement_eligible


def test_simulator_replays_same_policy_with_social_timeline():
    """Replay scripted group behavior deterministically."""
    for name in ("social_arrival_and_occlusion", "social_uncertain_and_offscreen"):
        first = run_scenario(name)
        assert first == run_scenario(name)
        events = [row for row in first["timeline"] if row["kind"] == "social_attention"]
        assert events
        assert all(not event["movement_eligible"] for event in events)
        assert (
            any(event["mode"] == "temporary_face_loss" for event in events)
            if "arrival" in name
            else any(event["mode"] == "offscreen_voice_request" for event in events)
        )


def test_quiet_group_then_long_speaker_and_group_reply():
    """Quiet crowds never scan, and a long speaking turn produces no forced rotation."""
    policy = SocialAttentionPolicy(SocialConfig(glances=True, backchannels=True))
    for tick in range(15):
        decision = _step(policy, tick, (1, 2, 3))
    assert decision.intent == "attend_group" and decision.primary is None
    for tick in range(15, 101):
        decision = _step(policy, tick, (1, 2, 3), speaker=1)
        assert decision.glance is None and decision.backchannel is None
    assert decision.primary == 1 and decision.people[0].speaking_turns == 1
    decision = _step(policy, 101, (1, 2, 3), conversation_state="SPEAKING", addressee_id=2)
    assert decision.primary == 2
    decision = _step(policy, 102, (1, 2, 3), conversation_state="SPEAKING", addressee_id=2)
    assert decision.mode == "group_speaking" and decision.primary == 2


def test_deadband_holds_close_bearings_and_nod_is_proposal():
    """Nearby arrivals need no new glance and a quiet boundary can suggest one nod."""
    policy = SocialAttentionPolicy(SocialConfig(glances=True, backchannels=True))
    for tick in range(35):
        ids = (1,) if tick < 22 else (1, 2)
        decision = _step(policy, tick, ids, speaker=1, world_bearings={1: 0.0, 2: 0.03})
        assert decision.glance is None
    decision = _step(policy, 35, world_bearings={1: 0.0, 2: 0.03})
    assert decision.backchannel == "nod" and not decision.movement_eligible
    assert _step(policy, 36).backchannel is None


def test_retained_voice_claim_in_silence_cannot_start_a_turn():
    """A cached voice match needs active speech before it can become speaker evidence."""
    policy = SocialAttentionPolicy()
    for tick in range(20):
        decision = policy.advance(
            now=tick / 5,
            people=[VisiblePerson(track_id, (0, 0), 100) for track_id in (1, 2)],
            speaker=SpeakerEvidence(1, "voice", 1.0, True),
        )
    assert decision.primary is None and all(person.speaking_turns == 0 for person in decision.people)


def test_simulated_reply_keeps_the_explicit_addressee():
    """Exercise the simulated transition from one participant to a group reply."""
    report = run_scenario("social_single_to_group_reply")
    events = [event for event in report["timeline"] if event["kind"] == "social_attention"]
    assert any(event["mode"] == "single_person" and event["primary"] == 1 for event in events)
    assert any(event["mode"] == "group_speaking" and event["primary"] == 1 for event in events)
    assert any(event["reason"] == "explicit_target" and event["primary"] == 2 for event in events)


def test_camera_stall_does_not_turn_the_partner_into_a_new_arrival():
    """No frames for 2 s (camera stall) is not the person leaving: the partner is kept on reacquisition."""
    policy = SocialAttentionPolicy()
    for tick in range(15):
        decision = _step(policy, tick, ids=(1,))
    assert decision.primary == 1
    # Ticks 15..24 (2 s): no advance calls at all, as when no camera frames arrive.
    decision = _step(policy, 25, ids=(1,))
    assert decision.primary == 1 and decision.intent == "attend"


def test_presenting_to_the_group_sweeps_silent_audience_and_returns_to_the_co_host():
    """A co-host (1) asked Reachy to tell the others: while it speaks to the group it looks at each audience member."""
    from reachy_mini_conversation_app.attention.group_gaze import select_group_gaze

    policy = SocialAttentionPolicy()  # Ordinary glances off: presenting works on its own.
    for tick in range(21):
        _step(policy, tick, ids=(1, 2, 3, 4), speaker=1)  # The co-host speaks and becomes the partner.
    looks, targets = [], []
    for tick in range(21, 101):  # 16 s of Reachy speaking to the group.
        decision = _step(
            policy, tick, ids=(1, 2, 3, 4), responding=True, conversation_state="SPEAKING", group_addressed=True
        )
        looks.append(decision.glance)
        selection = select_group_gaze(decision, {1, 2, 3, 4}, {1, 2, 3, 4}, now=tick / 5, enabled=True)
        targets.append(selection.target)
    assert decision.primary == 1
    assert {2, 3, 4} <= {look for look in looks if look is not None}  # Every silent audience member gets a look.
    assert 1 in targets and {2, 3, 4} <= set(targets)  # Gaze moves between the audience and back to the co-host.
    assert all(person.role in {Role.ATTENTIVE, Role.SIDE, Role.BYSTANDER, Role.SPEAKER} for person in decision.people)


def test_presenting_needs_a_group_address():
    """The presenting sweep needs the response to address the group."""
    policy = SocialAttentionPolicy()
    for tick in range(21):
        _step(policy, tick, ids=(1, 2, 3), speaker=1)
    for tick in range(21, 61):  # Speaking to the co-host alone: no audience sweep.
        decision = _step(policy, tick, ids=(1, 2, 3), responding=True, conversation_state="SPEAKING", addressee_id=1)
        assert decision.glance is None
