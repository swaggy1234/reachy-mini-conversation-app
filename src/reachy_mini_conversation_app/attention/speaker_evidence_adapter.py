"""Speaker-to-face evidence adapter for MultipartyAttentionPolicy.

Maps raw audio + visual observations into policy evidence **without** treating
DoA proximity or sole-visible faces as verified speakers.

Canonical import::

    from reachy_mini_conversation_app.attention.speaker_evidence_adapter import (
        SpeakerEvidenceAdapter,
    )

Compatibility shim (same module object)::

    from reachy_mini_conversation_app.speaker_evidence_adapter import SpeakerEvidenceAdapter

Used by:
- production dry-run (`people.py`) when wired
- isolated crowd simulator (`simulation.crowd_sim`)
- out-of-process live probe (`scripts/multiparty_dryrun_probe.py`)

Does not import MovementManager, camera pipelines, or identity stores.
Does not enable motors. Experimental ASD scores remain non-verified.
"""

from __future__ import annotations
import time
from typing import Any, Literal
from dataclasses import field, asdict, dataclass

from reachy_mini_conversation_app.multiparty_attention import (
    VisiblePerson,
    EvidenceSource,
    SpeakerEvidence,
    speaker_is_verified,
    build_speaker_evidence,
)


SceneLabel = Literal[
    "silence",
    "unknown_speaker",
    "visible_claim",
    "offscreen_speech",
    "overlapping_speech",
    "stale",
    "no_audio",
]


@dataclass(frozen=True)
class AudioObservation:
    """One audio/DoA sample (robot-relative DoA when angle present)."""

    speech_detected: bool
    doa_angle_rad: float | None
    timestamp_mono: float
    source: str = "daemon_doa"
    latency_ms: float | None = None
    ok: bool = True


@dataclass(frozen=True)
class VisualObservation:
    """Visible physical tracks at a vision timestamp."""

    people: tuple[VisiblePerson, ...]
    timestamp_mono: float
    frame_id: int | None = None


@dataclass(frozen=True)
class DoAFaceClaim:
    """Uncertain spatial association from ActiveSpeakerFuser (or sim)."""

    track_id: int | None
    confident: bool
    angular_error_rad: float | None = None
    scene: str = "unknown_speaker"
    reason: str = ""
    active_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class SpeakerFaceEvidence:
    """Canonical packet between sensors and MultipartyAttentionPolicy."""

    track_id: int | None
    source: EvidenceSource
    confidence: float
    verified: bool
    ambiguous: bool
    unknown: bool
    offscreen_speech: bool
    overlapping: bool
    speech_active: bool
    observation_age_s: float
    audio_timestamp_mono: float | None
    visual_timestamp_mono: float | None
    av_skew_s: float | None
    doa_angle_rad: float | None
    detected_track_id: int | None
    scene: SceneLabel
    reason: str
    asd_score: float | None = None
    asd_used_for_verified: bool = False
    fresh: bool = True
    extras: dict[str, Any] = field(default_factory=dict)

    def to_policy_evidence(self) -> SpeakerEvidence:
        """Return the policy ``SpeakerEvidence``; stale evidence becomes an empty, zero-confidence claim."""
        return SpeakerEvidence(
            track_id=self.track_id if self.fresh else None,
            source=self.source if self.fresh else "none",
            confidence=self.confidence if self.fresh else 0.0,
            fresh=self.fresh,
            reason=self.reason,
        )

    def as_log_dict(self) -> dict[str, Any]:
        """Return the fields as a dict plus ``people_ids`` taken from ``extras["visible_ids"]``."""
        row = asdict(self)
        row["people_ids"] = list(self.extras.get("visible_ids", []))
        return row


@dataclass
class SpeakerEvidenceAdapter:
    """Build SpeakerFaceEvidence from live or synthetic observations."""

    stale_audio_s: float = 0.8
    stale_visual_s: float = 0.6
    max_av_skew_s: float = 0.75

    def adapt(
        self,
        *,
        visual: VisualObservation,
        audio: AudioObservation | None,
        doa_claim: DoAFaceClaim | None = None,
        voice_track_id: int | None = None,
        conversation_speech_active: bool = False,
        asd_scores: dict[int, float] | None = None,
        now: float | None = None,
        allow_asd_verified: bool = False,
    ) -> SpeakerFaceEvidence:
        """Produce evidence. ASD never verifies unless allow_asd_verified=True (off)."""
        stamp = time.monotonic() if now is None else now
        people = list(visual.people)
        visible_ids = [p.track_id for p in people]
        n = len(people)

        speech_audio = bool(audio and audio.ok and audio.speech_detected)
        speech_active = bool(conversation_speech_active or speech_audio)

        audio_age = None if audio is None else max(0.0, stamp - audio.timestamp_mono)
        visual_age = max(0.0, stamp - visual.timestamp_mono)
        av_skew = None
        if audio is not None:
            av_skew = abs(audio.timestamp_mono - visual.timestamp_mono)

        audio_stale = audio is None or (audio_age is not None and audio_age > self.stale_audio_s)
        visual_stale = visual_age > self.stale_visual_s
        skew_bad = av_skew is not None and av_skew > self.max_av_skew_s

        claim = doa_claim or DoAFaceClaim(track_id=None, confident=False)
        detected = claim.track_id if claim.track_id in visible_ids or claim.track_id is None else None
        if claim.track_id is not None and claim.track_id not in visible_ids:
            detected = None  # claim points at missing track

        overlapping = claim.scene in {"overlapping_speech", "OVERLAP", "overlap"} or len(claim.active_ids) > 1
        offscreen = (speech_active and n == 0) or claim.scene in {"offscreen_speaker", "OFFSCREEN", "offscreen_speech"}

        # Optional ASD peek — informational only by default.
        asd_best_id: int | None = None
        asd_best_score: float | None = None
        if asd_scores:
            ranked = sorted(
                ((tid, float(s)) for tid, s in asd_scores.items() if tid in visible_ids),
                key=lambda x: -x[1],
            )
            if ranked:
                asd_best_id, asd_best_score = ranked[0]

        sole_id = visible_ids[0] if n == 1 else None

        # Canonical classification via shared helper, then enforce verification rules.
        base = build_speaker_evidence(
            voice_track_id=voice_track_id if voice_track_id in visible_ids or voice_track_id is None else None,
            doa_track_id=detected if speech_active else None,
            doa_confident=bool(claim.confident and detected is not None),
            sole_visible_id=sole_id,
            speech_active=speech_active,
            visible_count=n,
        )

        # If ASD is present but not allowed to verify, never upgrade source to verified.
        source: EvidenceSource = base.source
        track_id = base.track_id
        confidence = base.confidence
        reason = base.reason

        if overlapping and speech_active:
            source = "none"
            track_id = None
            confidence = 0.0
            reason = claim.reason or "overlapping_speech_ambiguous"
        elif offscreen and speech_active and n == 0:
            source = "none"
            track_id = None
            confidence = 0.0
            reason = claim.reason or "offscreen_speech_no_face"
        elif speech_active and n > 1 and detected is None and voice_track_id is None:
            source = "none"
            track_id = None
            confidence = 0.0
            reason = claim.reason or "multi_face_unknown_speaker"
        elif asd_best_id is not None and asd_best_score is not None and asd_best_score >= 0.55 and allow_asd_verified:
            # Reserved path — disabled until ASD accuracy is evaluated.
            source = "verified"
            track_id = asd_best_id
            confidence = float(asd_best_score)
            reason = "asd_verified_experimental"

        verified = speaker_is_verified(source)
        # Hard rule: sole_visible and doa_uncertain are never verified.
        if source in {"sole_visible", "doa_uncertain", "none"}:
            verified = False
        if not allow_asd_verified and source == "verified" and reason.startswith("asd_"):
            verified = False
            source = "none"
            track_id = None
            confidence = 0.0
            reason = "asd_isolated_not_verified"

        ambiguous = overlapping or (
            speech_active and n > 1 and not verified and source in {"none", "doa_uncertain"} and not claim.confident
        )
        unknown = (
            (speech_active and not verified and track_id is None)
            or (speech_active and n > 1 and source == "none")
            or claim.scene in {"unknown_speaker", "UNKNOWN"}
        )

        fresh = True
        scene: SceneLabel = "silence"
        if audio_stale and not conversation_speech_active and not speech_audio:
            scene = "no_audio" if audio is None else "stale"
        if visual_stale or skew_bad:
            fresh = False
            if speech_active:
                scene = "stale"
        if not speech_active:
            scene = "silence"
        elif offscreen:
            scene = "offscreen_speech"
        elif overlapping:
            scene = "overlapping_speech"
        elif unknown or ambiguous:
            scene = "unknown_speaker"
        elif track_id is not None:
            scene = "visible_claim"

        if not fresh and source != "voice":
            # Stale non-voice evidence must not drive switches.
            source = "none"
            track_id = None
            confidence = 0.0
            reason = f"stale_observation visual_age={visual_age:.2f}s"
            verified = False

        obs_age = visual_age
        if audio_age is not None:
            obs_age = max(obs_age, audio_age)

        return SpeakerFaceEvidence(
            track_id=track_id,
            source=source,
            confidence=confidence,
            verified=verified,
            ambiguous=ambiguous,
            unknown=unknown,
            offscreen_speech=offscreen,
            overlapping=overlapping,
            speech_active=speech_active,
            observation_age_s=round(obs_age, 3),
            audio_timestamp_mono=None if audio is None else audio.timestamp_mono,
            visual_timestamp_mono=visual.timestamp_mono,
            av_skew_s=None if av_skew is None else round(av_skew, 3),
            doa_angle_rad=None if audio is None else audio.doa_angle_rad,
            detected_track_id=detected,
            scene=scene,
            reason=reason,
            asd_score=asd_best_score,
            asd_used_for_verified=bool(allow_asd_verified and verified and reason.startswith("asd_")),
            fresh=fresh,
            extras={
                "visible_ids": visible_ids,
                "voice_track_id": voice_track_id,
                "claim_scene": claim.scene,
                "claim_reason": claim.reason,
                "claim_confident": claim.confident,
                "audio_source": None if audio is None else audio.source,
                "audio_latency_ms": None if audio is None else audio.latency_ms,
                "frame_id": visual.frame_id,
                "asd_best_id": asd_best_id,
            },
        )

    def adapt_from_sim_claims(
        self,
        *,
        people: list[VisiblePerson],
        now: float,
        speech_active: bool,
        voice_track_id: int | None = None,
        doa_track_id: int | None = None,
        doa_confident: bool = False,
        doa_angle_rad: float | None = None,
        overlapping: bool = False,
        offscreen: bool = False,
        audio_delay_s: float = 0.0,
    ) -> SpeakerFaceEvidence:
        """Build evidence from simulator claims (noisy only; never ground-truth speaker ids)."""
        visual = VisualObservation(
            people=tuple(people),
            timestamp_mono=now,
            frame_id=None,
        )
        audio = AudioObservation(
            speech_detected=speech_active,
            doa_angle_rad=doa_angle_rad,
            timestamp_mono=now - max(0.0, audio_delay_s),
            source="sim_doa",
            ok=True,
        )
        scene = "silence"
        active: tuple[int, ...] = ()
        if overlapping and doa_track_id is not None:
            scene = "overlapping_speech"
            # Ambiguous pair: claimed id + another visible if present.
            others = [p.track_id for p in people if p.track_id != doa_track_id]
            active = (doa_track_id, others[0]) if others else (doa_track_id,)
        elif offscreen and speech_active:
            scene = "offscreen_speaker"
        elif doa_track_id is not None:
            scene = "visible_speaker"
            active = (doa_track_id,)
        elif speech_active:
            scene = "unknown_speaker"

        claim = DoAFaceClaim(
            track_id=None if overlapping or offscreen else doa_track_id,
            confident=bool(doa_confident and doa_track_id is not None and not overlapping),
            scene=scene,
            reason="sim_claim",
            active_ids=active,
        )
        return self.adapt(
            visual=visual,
            audio=audio,
            doa_claim=claim,
            voice_track_id=voice_track_id,
            conversation_speech_active=speech_active,
            asd_scores=None,
            now=now,
            allow_asd_verified=False,
        )
