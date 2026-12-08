"""Hardware-free virtual crowd simulator tests (isolated from motors/camera/identity)."""

from __future__ import annotations

from reachy_mini_conversation_app.multiparty_crowd_sim import (
    CrowdSimulator,
    IsolatedAttentionAdapter,
    compute_metrics,
    scenario_catalog,
    run_all_scenarios,
)


def test_adapter_does_not_import_production_pipelines() -> None:
    """The crowd simulator adapter does not import production pipelines."""
    import ast

    import reachy_mini_conversation_app.multiparty_crowd_sim as mod

    tree = ast.parse(open(mod.__file__, encoding="utf-8").read())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
            imported.update(alias.name for alias in node.names)
    forbidden = {"PeopleGaze", "MovementManager", "LocalIdentityStore", "update_tracking_faces"}
    assert forbidden.isdisjoint(imported)
    assert "multiparty_attention" in imported or "VisiblePerson" in imported


def test_catalog_covers_requested_behaviors() -> None:
    """The scenario catalog covers every requested behaviour."""
    names = set(scenario_catalog())
    for required in {
        "n2_natural_alt",
        "n2_turns",
        "n3_turns",
        "n4_crowd_hold",
        "n5_voice_priority",
        "interrupt",
        "overlap",
        "long_silence",
        "enter_leave",
        "speaker_walk",
        "cross",
        "silent_closer",
        "speaker_dropout",
        "no_evidence",
        "unknown_speaker",
        "noisy_doa",
        "tracking_loss_delay",
        "track_reassign",
    }:
        assert required in names


def test_deterministic_replay_fixed_seed() -> None:
    """Replays with a fixed seed are deterministic."""
    a = CrowdSimulator(dt=0.1, seed=7)
    b = CrowdSimulator(dt=0.1, seed=7)
    a.load("tracking_loss_delay", seed=7)
    b.load("tracking_loss_delay", seed=7)
    fa = a.run_all()
    fb = b.run_all()
    assert [f.proposed_gaze_id for f in fa] == [f.proposed_gaze_id for f in fb]
    assert [f.detected_speaker_id for f in fa] == [f.detected_speaker_id for f in fb]
    assert [f.reason for f in fa] == [f.reason for f in fb]


def test_pause_and_step() -> None:
    """A paused simulator advances only when stepped."""
    sim = CrowdSimulator(dt=0.1, seed=7)
    sim.load("n2_turns", seed=7)
    sim.paused = True
    assert sim.tick() is None or sim.step_i == 0
    frames = sim.step(5)
    assert len(frames) == 5
    assert sim.paused is True


def test_role_fields_separated() -> None:
    """Frames keep ground truth, detected, verified, proposed and addressee roles in separate fields."""
    sim = CrowdSimulator(dt=0.1, seed=7)
    sim.load("n2_natural_alt", seed=7)
    sim.run_all()
    mid = next(f for f in sim.frames if f.verified_speaker_id is not None)
    assert mid.gt_speakers
    assert "gt_speakers" in mid.__dict__
    assert "detected_speaker_id" in mid.__dict__
    assert "verified_speaker_id" in mid.__dict__
    assert "proposed_gaze_id" in mid.__dict__
    assert "addressee_id" in mid.__dict__
    # Voice evidence: detected == verified == GT when clean.
    assert mid.verified_speaker_id == mid.gt_speakers[0]
    assert mid.proposed_gaze_id == mid.verified_speaker_id


def test_silent_closer_does_not_steal_verified_primary() -> None:
    """A silent person moving closer does not steal the verified primary."""
    sim = CrowdSimulator(dt=0.1, seed=7)
    sim.load("silent_closer", seed=7)
    sim.run_all()
    late = [f for f in sim.frames if f.t >= 2.5]
    assert late
    assert all(f.proposed_gaze_id == 1 for f in late)


def test_doa_uncertain_does_not_force_incorrect_switch() -> None:
    """Uncertain DoA does not force an incorrect switch."""
    sim = CrowdSimulator(dt=0.1, seed=7)
    sim.load("no_evidence", seed=7)
    sim.run_all()
    metrics = compute_metrics(sim.frames)
    assert metrics["incorrect_attention_switches"] == 0
    doa_frames = [f for f in sim.frames if f.believed_source == "doa_uncertain"]
    assert doa_frames
    assert all(f.proposed_gaze_id == 2 for f in doa_frames)


def test_unknown_speaker_holds_without_verified_evidence() -> None:
    """An unknown speaker holds the gaze without verified evidence."""
    sim = CrowdSimulator(dt=0.1, seed=7)
    sim.load("unknown_speaker", seed=7)
    sim.run_all()
    unknown = [f for f in sim.frames if 2.0 <= f.t < 4.5]
    assert unknown
    assert all(f.verified_speaker_id is None for f in unknown)
    # Should not chase phantom track 99; hold addressee/previous.
    assert all(f.proposed_gaze_id in {1, 2} for f in unknown)
    assert all(f.proposed_gaze_id != 99 for f in unknown)
    metrics = compute_metrics(sim.frames)
    assert metrics["unknown_hold_rate"] is not None
    assert metrics["unknown_hold_rate"] >= 0.8


def test_noisy_doa_avoids_incorrect_attention_switches() -> None:
    """Noisy DoA causes no incorrect attention switches."""
    sim = CrowdSimulator(dt=0.1, seed=7)
    sim.load("noisy_doa", seed=7)
    sim.run_all()
    metrics = compute_metrics(sim.frames, switch_latencies=sim._switch_latencies)
    assert metrics["doa_uncertain_frames"] > 0
    assert metrics["incorrect_attention_switches"] == 0


def test_long_silence_no_unnecessary_switches() -> None:
    """A long silence causes no unnecessary switches."""
    sim = CrowdSimulator(dt=0.1, seed=7)
    sim.load("long_silence", seed=7)
    sim.run_all()
    metrics = compute_metrics(sim.frames)
    assert metrics["unnecessary_silence_switches"] == 0


def test_track_reassign_continues_on_new_id() -> None:
    """After a track is reassigned, the gaze continues on the new id."""
    sim = CrowdSimulator(dt=0.1, seed=7)
    sim.load("track_reassign", seed=7)
    sim.run_all()
    after = [f for f in sim.frames if f.t >= 2.2]
    assert after
    assert any(f.proposed_gaze_id == 11 for f in after)
    assert all(f.proposed_gaze_id != 1 for f in after if f.t >= 2.5)


def test_speaker_walk_keeps_verified_speaker() -> None:
    """A walking speaker keeps the verified-speaker gaze."""
    sim = CrowdSimulator(dt=0.1, seed=7)
    sim.load("speaker_walk", seed=7)
    sim.run_all()
    walking = [f for f in sim.frames if 1.0 <= f.t < 4.0]
    assert walking
    assert all(f.proposed_gaze_id == 1 for f in walking if f.verified_speaker_id == 1)


def test_cross_keeps_track_id_not_position() -> None:
    """When people cross, the gaze follows the track id, not the position."""
    sim = CrowdSimulator(dt=0.1, seed=7)
    sim.load("cross", seed=7)
    sim.run_all()
    after = [f for f in sim.frames if f.t >= 2.0]
    assert after
    assert all(f.proposed_gaze_id == 1 for f in after)


def test_timeline_includes_turns_and_switches() -> None:
    """The timeline includes speaker turns and gaze switches."""
    sim = CrowdSimulator(dt=0.1, seed=7)
    sim.load("n2_natural_alt", seed=7)
    sim.run_all()
    tl = sim.timeline()
    kinds = {e["kind"] for e in tl}
    assert "speaker_turn" in kinds
    assert "gaze_switch" in kinds or "gaze_hold_start" in kinds


def test_run_all_scenarios_seeded_metrics_report() -> None:
    """Running all scenarios with a seed gives a reproducible metrics report."""
    report = run_all_scenarios(dt=0.1, seed=7)
    assert report["totals"]["seed"] == 7
    assert report["totals"]["scenarios"] >= 15
    assert report["totals"]["incorrect_attention_switches"] == 0
    n2 = report["by_scenario"]["n2_turns"]["metrics"]
    assert n2["gaze_switches"] >= 1
    assert n2["speaker_selection_accuracy"] == 1.0
    assert n2["correct_speaker_gaze_proportion"] == 1.0
    # Same seed → identical report
    report2 = run_all_scenarios(dt=0.1, seed=7)
    assert report["totals"] == report2["totals"]


def test_isolated_adapter_reset() -> None:
    """Resetting the isolated adapter clears its last gaze."""
    adapter = IsolatedAttentionAdapter()
    adapter._last_gaze = 9
    adapter.reset()
    assert adapter._last_gaze is None


def test_departed_speaker_claim_expires_without_removing_social_loss_grace() -> None:
    """A departed speaker's claim expires without removing the social loss grace."""
    sim = CrowdSimulator(dt=0.1, seed=7)
    sim.load("enter_leave")
    sim.run_all()
    departure = next(frame for frame in sim.frames if frame.t == 3.5)
    assert departure.detected_speaker_id is None
    assert departure.social["primary"] == 1
    assert departure.group_selection["target"] is None
    assert all(frame.detected_speaker_id is None for frame in sim.frames if frame.t >= 3.5)


def test_temporary_occlusion_keeps_speech_ground_truth_but_hides_claim() -> None:
    """A temporary occlusion keeps speech ground truth but hides the speaker claim."""
    sim = CrowdSimulator(dt=0.1, seed=7)
    sim.load("speaker_dropout")
    sim.run_all()
    hidden = next(frame for frame in sim.frames if frame.t == 2.0)
    assert hidden.gt_speakers == [1]
    assert hidden.detected_speaker_id is None
