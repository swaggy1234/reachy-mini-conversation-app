"""Tests for speaker-to-face evidence adapter (no motors / no false verified)."""

from __future__ import annotations

from reachy_mini_conversation_app.multiparty_attention import VisiblePerson
from reachy_mini_conversation_app.speaker_evidence_adapter import (
    DoAFaceClaim,
    AudioObservation,
    VisualObservation,
    SpeakerEvidenceAdapter,
)


def _person(tid: int, x: float = 400.0) -> VisiblePerson:
    return VisiblePerson(track_id=tid, center_xy=(x, 360.0), box_area=120.0 * 150.0)


def test_sole_visible_not_verified() -> None:
    """A sole visible person is not treated as a verified speaker."""
    adapter = SpeakerEvidenceAdapter()
    packet = adapter.adapt(
        visual=VisualObservation(people=(_person(1),), timestamp_mono=10.0),
        audio=AudioObservation(speech_detected=True, doa_angle_rad=1.57, timestamp_mono=10.0),
        doa_claim=DoAFaceClaim(track_id=1, confident=True, scene="visible_speaker"),
        conversation_speech_active=True,
        now=10.05,
    )
    assert packet.source == "sole_visible"
    assert packet.verified is False
    assert packet.track_id == 1


def test_doa_never_verified() -> None:
    """A DoA claim is never treated as verified."""
    adapter = SpeakerEvidenceAdapter()
    packet = adapter.adapt(
        visual=VisualObservation(people=(_person(1, 300), _person(2, 900)), timestamp_mono=10.0),
        audio=AudioObservation(speech_detected=True, doa_angle_rad=1.2, timestamp_mono=10.0),
        doa_claim=DoAFaceClaim(track_id=2, confident=True, scene="visible_speaker", active_ids=(2,)),
        conversation_speech_active=True,
        now=10.05,
    )
    assert packet.source == "doa_uncertain"
    assert packet.verified is False
    assert packet.detected_track_id == 2


def test_unknown_when_multi_face_no_claim() -> None:
    """Several faces with no claim give unknown, unverified evidence."""
    adapter = SpeakerEvidenceAdapter()
    packet = adapter.adapt(
        visual=VisualObservation(people=(_person(1), _person(2)), timestamp_mono=10.0),
        audio=AudioObservation(speech_detected=True, doa_angle_rad=1.5, timestamp_mono=10.0),
        doa_claim=DoAFaceClaim(track_id=None, confident=False, scene="unknown_speaker"),
        conversation_speech_active=True,
        now=10.05,
    )
    assert packet.unknown is True
    assert packet.verified is False
    assert packet.track_id is None


def test_offscreen_speech() -> None:
    """Speech with no face in view is reported as off-screen."""
    adapter = SpeakerEvidenceAdapter()
    packet = adapter.adapt(
        visual=VisualObservation(people=(), timestamp_mono=10.0),
        audio=AudioObservation(speech_detected=True, doa_angle_rad=0.2, timestamp_mono=10.0),
        doa_claim=DoAFaceClaim(track_id=None, confident=False, scene="offscreen_speaker"),
        conversation_speech_active=True,
        now=10.05,
    )
    assert packet.offscreen_speech is True
    assert packet.verified is False
    assert packet.track_id is None


def test_overlap_ambiguous() -> None:
    """Overlapping speech is reported as ambiguous."""
    adapter = SpeakerEvidenceAdapter()
    packet = adapter.adapt(
        visual=VisualObservation(people=(_person(1), _person(2)), timestamp_mono=10.0),
        audio=AudioObservation(speech_detected=True, doa_angle_rad=1.5, timestamp_mono=10.0),
        doa_claim=DoAFaceClaim(
            track_id=1,
            confident=False,
            scene="overlapping_speech",
            active_ids=(1, 2),
        ),
        conversation_speech_active=True,
        now=10.05,
    )
    assert packet.overlapping is True
    assert packet.ambiguous is True
    assert packet.verified is False


def test_asd_scores_not_verified_by_default() -> None:
    """ASD scores do not verify a speaker unless allowed."""
    adapter = SpeakerEvidenceAdapter()
    packet = adapter.adapt(
        visual=VisualObservation(people=(_person(1), _person(2)), timestamp_mono=10.0),
        audio=AudioObservation(speech_detected=True, doa_angle_rad=1.5, timestamp_mono=10.0),
        doa_claim=DoAFaceClaim(track_id=None, confident=False, scene="unknown_speaker"),
        asd_scores={1: 0.91, 2: 0.2},
        conversation_speech_active=True,
        now=10.05,
        allow_asd_verified=False,
    )
    assert packet.verified is False
    assert packet.asd_used_for_verified is False
    assert packet.asd_score == 0.91


def test_voice_is_verified() -> None:
    """A voice match is verified."""
    adapter = SpeakerEvidenceAdapter()
    packet = adapter.adapt(
        visual=VisualObservation(people=(_person(1), _person(2)), timestamp_mono=10.0),
        audio=AudioObservation(speech_detected=True, doa_angle_rad=1.5, timestamp_mono=10.0),
        voice_track_id=1,
        conversation_speech_active=True,
        now=10.05,
    )
    assert packet.source == "voice"
    assert packet.verified is True
    assert packet.track_id == 1


def test_sim_path_never_sees_ground_truth_label() -> None:
    """Policy evidence must come from claims, not GT speaker ids."""
    adapter = SpeakerEvidenceAdapter()
    people = [_person(1), _person(2), _person(3)]
    # GT speaker is 3, but evidence claim wrongly points at 1.
    packet = adapter.adapt_from_sim_claims(
        people=people,
        now=1.0,
        speech_active=True,
        doa_track_id=1,
        doa_confident=True,
    )
    assert packet.detected_track_id == 1
    assert packet.verified is False
    assert 3 not in {packet.track_id, packet.detected_track_id} or packet.track_id == 1
