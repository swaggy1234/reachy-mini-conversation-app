"""Identity manager, registry, confirmation, and learning gate unit tests."""

from __future__ import annotations
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pytest

from reachy_mini_conversation_app.identity.types import IdentityState
from reachy_mini_conversation_app.identity.config import RecognitionThresholds
from reachy_mini_conversation_app.identity.gallery import FaceGallery
from reachy_mini_conversation_app.identity.manager import IdentityManager
from reachy_mini_conversation_app.identity.matcher import rank_profiles
from reachy_mini_conversation_app.identity.learning import ContinualLearningGate
from reachy_mini_conversation_app.identity.registry import IdentityRegistry
from reachy_mini_conversation_app.identity.confirmation import (
    ConfirmationOutcome,
)


def _thresholds() -> RecognitionThresholds:
    return RecognitionThresholds(
        candidate=0.55,
        strong=0.70,
        learning=0.80,
        margin=0.08,
        required_votes=3,
        keep_alive=0.40,
    )


def test_duplicate_identity_claims_rejected() -> None:
    """A second claim on an owned identity is rejected until it is released."""
    reg = IdentityRegistry()
    assert reg.claim(1, track_id=10).ok
    assert not reg.claim(1, track_id=11).ok
    assert reg.owner(1) == 10
    assert reg.release(1, 10)
    assert reg.claim(1, track_id=11).ok


def test_reservation_and_release_track() -> None:
    """Releasing a track releases every identity it reserved."""
    reg = IdentityRegistry()
    reg.claim(1, 5)
    reg.claim(2, 5)
    released = reg.release_track(5)
    assert set(released) == {1, 2}
    assert reg.owner(1) is None


def test_candidate_versus_confirmed_state() -> None:
    """Weak matches stay CANDIDATE and strong voted matches await confirmation rather than confirming."""
    mgr = IdentityManager(thresholds=_thresholds())
    mgr.ensure_track(1, 0)
    ranked = rank_profiles([(7, "Ada", 0.60)], _thresholds())
    ev = mgr.build_evidence(track_id=1, appearance_generation=0, ranked=ranked, frame_id=1)
    out = mgr.observe(ev)
    assert out.snapshot.state == IdentityState.CANDIDATE
    assert out.snapshot.confirmed_name is None

    # Strong + votes → awaiting confirmation, not confirmed.
    for frame in range(2, 6):
        ranked = rank_profiles([(7, "Ada", 0.75)], _thresholds())
        ev = mgr.build_evidence(track_id=1, appearance_generation=0, ranked=ranked, frame_id=frame)
        out = mgr.observe(ev)
    assert out.snapshot.state == IdentityState.AWAITING_CONFIRMATION
    assert out.snapshot.confirmed_name is None
    assert out.queued_confirmation or mgr.confirmations.poll_active() is not None


def test_delayed_embedding_stale_generation_ignored() -> None:
    """Delayed embedding evidence from a stale appearance generation is ignored."""
    mgr = IdentityManager(thresholds=_thresholds())
    mgr.ensure_track(1, 0)
    mgr.invalidate_track(1, reason="swap", bump_generation=True)
    # Track generation is now 1; evidence for gen 0 must be rejected.
    snap_before = mgr.snapshot(1)
    assert snap_before is not None
    gen = snap_before.appearance_generation
    ranked = rank_profiles([(7, "Ada", 0.90)], _thresholds())
    ev = mgr.build_evidence(track_id=1, appearance_generation=gen - 1, ranked=ranked, frame_id=99)
    out = mgr.observe(ev)
    assert out.rejected_reason == "stale_appearance_generation"
    assert out.snapshot.confirmed_name is None


def test_assign_confirmed_resyncs_stale_manager_generation() -> None:
    """Dashboard enroll must work after anon re-ID left the manager ahead."""
    mgr = IdentityManager(thresholds=_thresholds())
    mgr.ensure_track(1, 12)
    mgr.assign_confirmed(1, appearance_generation=12, profile_id=7, name="Ada", source="prior")
    # Caller track generation fell behind (reclaim reused Person 1 with a low gen).
    snap = mgr.assign_confirmed(1, appearance_generation=2, profile_id=7, name="Ada", source="dashboard_explicit_name")
    assert snap is not None
    assert snap.confirmed_name == "Ada"
    assert snap.appearance_generation == 2
    assert mgr.registry.owner(7) == 1


def test_gradual_track_swap_invalidation_clears_name() -> None:
    """Invalidating a track after a gradual swap clears its confirmed name."""
    mgr = IdentityManager(thresholds=_thresholds())
    mgr.ensure_track(1, 0)
    snap = mgr.assign_confirmed(1, appearance_generation=0, profile_id=7, name="Ada", source="test")
    assert snap is not None and snap.confirmed_name == "Ada"
    mgr.invalidate_track(1, reason="track_jump", bump_generation=True)
    snap2 = mgr.snapshot(1)
    assert snap2 is not None
    assert snap2.state == IdentityState.UNKNOWN
    assert snap2.confirmed_name is None
    assert mgr.registry.owner(7) is None


def test_incorrect_verbal_confirmation_no() -> None:
    """Answering no to a verbal confirmation does not bind the name."""
    mgr = IdentityManager(thresholds=_thresholds())
    mgr.ensure_track(1, 0)
    for frame in range(1, 5):
        ranked = rank_profiles([(7, "Ada", 0.80)], _thresholds())
        mgr.observe(mgr.build_evidence(track_id=1, appearance_generation=0, ranked=ranked, frame_id=frame))
    active = mgr.confirmations.poll_active()
    assert active is not None
    result = mgr.confirmations.complete_active(ConfirmationOutcome.NO)
    assert result is not None
    snap = mgr.confirm(result)
    assert snap is not None
    assert snap.state == IdentityState.UNKNOWN
    assert snap.confirmed_name is None


def test_ambiguous_speaker_attribution_blocks_name_bind() -> None:
    """Unreliable speaker attribution blocks binding a spoken name."""
    mgr = IdentityManager(thresholds=_thresholds())
    mgr.ensure_track(1, 0)
    mgr.confirmations.enqueue_unknown(1, 0)
    active = mgr.confirmations.poll_active()
    assert active is not None
    result = mgr.confirmations.complete_active(ConfirmationOutcome.YES)
    assert result is not None
    from dataclasses import replace

    result = replace(result, spoken_name="Bob", speaker_attribution_reliable=False)
    snap = mgr.confirm(result, speaker_attribution_reliable=False)
    assert snap is not None
    assert snap.confirmed_name is None


def test_learning_rejection_without_consent() -> None:
    """Face learning is rejected without consent."""
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "guest_profiles.sqlite3"
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE profiles (id INTEGER PRIMARY KEY, name TEXT, voice_embedding BLOB)")
        con.execute(
            "CREATE TABLE face_vectors (id INTEGER PRIMARY KEY, profile_id INTEGER, "
            "embedding BLOB, model TEXT, trusted INTEGER DEFAULT 1, quarantined INTEGER DEFAULT 0, "
            "source TEXT DEFAULT 'enrollment', created_at INTEGER)"
        )
        vec = np.ones(8, dtype=np.float32)
        vec = vec / np.linalg.norm(vec)
        con.execute("INSERT INTO profiles(id, name, voice_embedding) VALUES (1, 'Ada', X'')")
        con.execute(
            "INSERT INTO face_vectors(profile_id, embedding, model, trusted, quarantined, source) "
            "VALUES (1, ?, 'ArcFace', 1, 0, 'enrollment')",
            (vec.tobytes(),),
        )
        con.commit()
        con.close()
        gate = ContinualLearningGate(db, enabled=True, thresholds=_thresholds())
        decision = gate.evaluate(
            profile_id=1,
            embedding=vec,
            similarity=0.95,
            confirmed=True,
            consent=False,
            continuity_ok=True,
            conflict_free=True,
            quality_ok=True,
            diversity_ok=True,
        )
        assert not decision.accepted
        assert decision.reason == "biometric_consent_required"


def test_gallery_contamination_flags_outliers() -> None:
    """Gallery contamination checks flag outlier face vectors."""
    from reachy_mini_conversation_app.face_embeddings import FACE_MODEL

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "g.sqlite3"
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE profiles (id INTEGER PRIMARY KEY, name TEXT, voice_embedding BLOB)")
        con.execute(
            "CREATE TABLE face_vectors (id INTEGER PRIMARY KEY, profile_id INTEGER, embedding BLOB, model TEXT)"
        )
        con.execute("INSERT INTO profiles(id, name, voice_embedding) VALUES (1, 'Ada', X'')")
        main = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        outlier = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        for i, v in enumerate([main, main * 0.99 + 0.01, outlier], start=1):
            v = v / np.linalg.norm(v)
            # Audit filters by the active FACE_MODEL tag (currently insightface-buffalo_l).
            con.execute(
                "INSERT INTO face_vectors(id, profile_id, embedding, model) VALUES (?, 1, ?, ?)",
                (i, v.tobytes(), FACE_MODEL),
            )
        con.commit()
        con.close()
        report = FaceGallery(db).audit()
        assert 3 in report.suspicious_vector_ids
        # Quarantine is opt-in and non-destructive.
        ids = FaceGallery(db).quarantine_suspicious(dry_run=True)
        assert 3 in ids
        FaceGallery(db).quarantine(3, reason="test_outlier")
        active = FaceGallery(db).load_active_templates()
        assert all(vid != 3 for vid, *_ in active)


def test_config_validation() -> None:
    """Recognition thresholds reject inconsistent orderings."""
    with pytest.raises(ValueError):
        RecognitionThresholds(candidate=0.8, strong=0.7, learning=0.9)
    with pytest.raises(ValueError):
        RecognitionThresholds(candidate=0.55, strong=0.7, learning=0.8, keep_alive=0.6)


def test_duplicate_frame_not_independent_vote() -> None:
    """A repeated frame id does not count as an independent vote."""
    mgr = IdentityManager(thresholds=_thresholds())
    mgr.ensure_track(1, 0)
    ranked = rank_profiles([(7, "Ada", 0.75)], _thresholds())
    mgr.observe(mgr.build_evidence(track_id=1, appearance_generation=0, ranked=ranked, frame_id=1))
    out = mgr.observe(mgr.build_evidence(track_id=1, appearance_generation=0, ranked=ranked, frame_id=1))
    assert out.rejected_reason == "duplicate_frame"
    assert out.snapshot.votes == 1


@pytest.mark.parametrize("other_visitor_present", [False, True])
def test_registry_conflict_can_request_confirmation_after_release(other_visitor_present: bool) -> None:
    """A registry conflict can request confirmation once the identity is released."""
    manager = IdentityManager(thresholds=_thresholds())
    manager.assign_confirmed(1, appearance_generation=0, profile_id=7, name="Ada", source="test")
    if other_visitor_present:
        manager.assign_confirmed(2, appearance_generation=0, profile_id=8, name="Jo", source="test")
    ranked = rank_profiles([(7, "Ada", 0.90)], _thresholds())

    def observe(frame_id: int):
        return manager.observe(
            manager.build_evidence(
                track_id=3,
                appearance_generation=0,
                ranked=ranked,
                frame_id=frame_id,
            )
        )

    for frame in range(1, 5):
        result = observe(frame)
    assert result.snapshot.state == IdentityState.CONFLICTED
    assert not result.queued_confirmation
    assert manager.registry.owner(7) == 1

    manager.release_track(1)
    result = observe(5)
    assert result.snapshot.state == IdentityState.AWAITING_CONFIRMATION
    assert result.queued_confirmation
    assert result.snapshot.confirmed_name is None
    assert manager.registry.owner(7) == 3
    assert (
        manager.assign_confirmed(3, appearance_generation=0, profile_id=7, name="Ada", source="test").confirmed_name
        == "Ada"
    )
    manager.release_track(3)
    for frame_id in range(6, 9):
        returning = manager.observe(
            manager.build_evidence(
                track_id=4,
                appearance_generation=0,
                ranked=ranked,
                frame_id=frame_id,
            )
        )
    assert returning.snapshot.state == IdentityState.AWAITING_CONFIRMATION
    assert not manager.snapshot(3)
    assert manager.registry.snapshot() == ({7: 4, 8: 2} if other_visitor_present else {7: 4})
    if other_visitor_present:
        assert manager.snapshot(2).confirmed_name == "Jo"
