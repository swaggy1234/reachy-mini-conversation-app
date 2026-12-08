"""Identity lifecycle and state transitions — sole authority for confirmed assignments.

Workers submit RecognitionEvidence. Dashboard / conversation consume snapshots.
Physical track continuity is validated by the caller (appearance_generation);
delayed embeddings for stale generations are ignored.
"""

from __future__ import annotations
import logging
import threading
from dataclasses import dataclass

from reachy_mini_conversation_app.identity.types import (
    ALLOWED_TRANSITIONS,
    IdentityState,
    ConfirmationRequest,
    RecognitionEvidence,
    TrackIdentitySnapshot,
)
from reachy_mini_conversation_app.identity.config import (
    DEFAULT_THRESHOLDS,
    RecognitionThresholds,
)
from reachy_mini_conversation_app.identity.matcher import RankedCandidate, rank_profiles
from reachy_mini_conversation_app.identity.registry import IdentityRegistry
from reachy_mini_conversation_app.identity.confirmation import (
    ConfirmationQueue,
    ConfirmationResult,
    ConfirmationOutcome,
)


logger = logging.getLogger(__name__)


@dataclass
class _TrackRecord:
    track_id: int
    appearance_generation: int = 0
    state: IdentityState = IdentityState.UNKNOWN
    candidate_profile_id: int | None = None
    candidate_name: str | None = None
    confirmed_profile_id: int | None = None
    confirmed_name: str | None = None
    best_similarity: float | None = None
    second_similarity: float | None = None
    margin: float | None = None
    votes: int = 0
    vote_name: str | None = None
    last_frame_id: int | None = None
    confirmation_source: str | None = None
    continuity_ok: bool = True
    registry_conflict_profile_id: int | None = None


@dataclass
class ObserveResult:
    """Side-effect summary after ingesting evidence (no speech I/O here)."""

    snapshot: TrackIdentitySnapshot
    transitioned: bool
    queued_confirmation: bool = False
    rejected_reason: str | None = None


class IdentityManager:
    """Central identity state machine + exclusivity registry.

    Mutable state: ``_tracks`` and ``registry`` under ``_lock``.
    Do not hold ``_lock`` during ArcFace / DB / network / TTS.
    """

    def __init__(
        self,
        *,
        thresholds: RecognitionThresholds | None = None,
        registry: IdentityRegistry | None = None,
        confirmations: ConfirmationQueue | None = None,
    ) -> None:
        """Create the identity state machine with its thresholds, profile registry and confirmation queue."""
        self._lock = threading.RLock()
        self._thresholds = thresholds or DEFAULT_THRESHOLDS
        self.registry = registry or IdentityRegistry()
        self.confirmations = confirmations or ConfirmationQueue()
        self._tracks: dict[int, _TrackRecord] = {}

    @property
    def thresholds(self) -> RecognitionThresholds:
        """Return the active recognition thresholds."""
        return self._thresholds

    def set_thresholds(self, thresholds: RecognitionThresholds) -> None:
        """Validate and install new recognition thresholds."""
        thresholds.__post_init__()  # validate
        with self._lock:
            self._thresholds = thresholds

    def ensure_track(self, track_id: int, appearance_generation: int) -> None:
        """Register track_id, invalidating its identity when the appearance generation advances."""
        with self._lock:
            rec = self._tracks.get(track_id)
            if rec is None:
                self._tracks[track_id] = _TrackRecord(track_id=track_id, appearance_generation=appearance_generation)
                return
            if appearance_generation > rec.appearance_generation:
                self._invalidate_locked(rec, reason="appearance_generation_bump")
                rec.appearance_generation = appearance_generation

    def invalidate_track(self, track_id: int, *, reason: str, bump_generation: bool = True) -> None:
        """Clear confirmed/candidate state when physical continuity is uncertain."""
        with self._lock:
            rec = self._tracks.get(track_id)
            if rec is None:
                return
            self._invalidate_locked(rec, reason=reason)
            if bump_generation:
                rec.appearance_generation += 1
            self.confirmations.cancel_track(track_id)

    def release_track(self, track_id: int) -> None:
        """Forget track_id and release its profile claims and pending prompts."""
        with self._lock:
            rec = self._tracks.pop(track_id, None)
            self.registry.release_track(track_id)
            self.confirmations.cancel_track(track_id)
            if rec is not None:
                logger.debug("Released identity track=%s", track_id)

    def snapshot(self, track_id: int) -> TrackIdentitySnapshot | None:
        """Return the identity snapshot for track_id, or None if unknown."""
        with self._lock:
            rec = self._tracks.get(track_id)
            if rec is None:
                return None
            return self._snapshot_locked(rec)

    def snapshots(self) -> list[TrackIdentitySnapshot]:
        """Return identity snapshots for every known track."""
        with self._lock:
            return [self._snapshot_locked(r) for r in self._tracks.values()]

    def build_evidence(
        self,
        *,
        track_id: int,
        appearance_generation: int,
        ranked: RankedCandidate,
        frame_id: int | None = None,
    ) -> RecognitionEvidence:
        """Build recognition evidence for a track from ranked gallery candidates."""
        return RecognitionEvidence(
            track_id=track_id,
            appearance_generation=appearance_generation,
            best_profile_id=ranked.best_profile_id,
            best_name=ranked.best_name,
            best_similarity=ranked.best_similarity,
            second_similarity=ranked.second_similarity,
            margin=ranked.margin,
            above_candidate=ranked.above_candidate,
            above_strong=ranked.above_strong,
            above_learning=ranked.above_learning,
            ambiguous=ranked.ambiguous,
            frame_id=frame_id,
        )

    def rank_scores(self, scores: list[tuple[int, str, float]]) -> RankedCandidate:
        """Rank gallery (profile_id, name, score) matches with the current thresholds."""
        return rank_profiles(scores, self._thresholds)

    def observe(self, evidence: RecognitionEvidence) -> ObserveResult:
        """Ingest recognition evidence. Never auto-confirms from candidate threshold.

        Strong + enough non-duplicate votes → AWAITING_CONFIRMATION (queue prompt).
        Confirmation / enroll paths call ``confirm`` / ``assign_confirmed``.
        """
        with self._lock:
            rec = self._tracks.get(evidence.track_id)
            if rec is None:
                rec = _TrackRecord(
                    track_id=evidence.track_id,
                    appearance_generation=evidence.appearance_generation,
                )
                self._tracks[evidence.track_id] = rec
            if evidence.appearance_generation != rec.appearance_generation:
                return ObserveResult(
                    snapshot=self._snapshot_locked(rec),
                    transitioned=False,
                    rejected_reason="stale_appearance_generation",
                )
            if not rec.continuity_ok:
                return ObserveResult(
                    snapshot=self._snapshot_locked(rec),
                    transitioned=False,
                    rejected_reason="continuity_uncertain",
                )
            # Duplicate frame: do not count as independent observation.
            if (
                evidence.frame_id is not None
                and rec.last_frame_id is not None
                and evidence.frame_id == rec.last_frame_id
            ):
                return ObserveResult(
                    snapshot=self._snapshot_locked(rec),
                    transitioned=False,
                    rejected_reason="duplicate_frame",
                )
            if evidence.frame_id is not None:
                rec.last_frame_id = evidence.frame_id

            rec.best_similarity = evidence.best_similarity
            rec.second_similarity = evidence.second_similarity
            rec.margin = evidence.margin
            transitioned = False
            queued = False

            if rec.state == IdentityState.CONFIRMED:
                # Keep-alive / conflict detection for confirmed tracks.
                if evidence.ambiguous:
                    transitioned = self._transition_locked(
                        rec, IdentityState.CONFLICTED, reason="ambiguous_while_confirmed"
                    )
                    if rec.confirmed_profile_id is not None:
                        self.registry.release(rec.confirmed_profile_id, rec.track_id)
                    rec.confirmed_profile_id = None
                    rec.confirmed_name = None
                elif (
                    evidence.best_name
                    and rec.confirmed_name
                    and evidence.best_name.casefold() != rec.confirmed_name.casefold()
                    and evidence.above_strong
                ):
                    transitioned = self._transition_locked(
                        rec, IdentityState.CONFLICTED, reason="strong_other_identity"
                    )
                    if rec.confirmed_profile_id is not None:
                        self.registry.release(rec.confirmed_profile_id, rec.track_id)
                    rec.confirmed_profile_id = None
                    rec.confirmed_name = None
                return ObserveResult(
                    snapshot=self._snapshot_locked(rec),
                    transitioned=transitioned,
                )

            if evidence.ambiguous or not evidence.above_candidate or evidence.best_name is None:
                if rec.state in {
                    IdentityState.CANDIDATE,
                    IdentityState.AWAITING_CONFIRMATION,
                }:
                    # Soft decay: reset votes on clear miss.
                    if evidence.best_similarity is not None and evidence.best_similarity < self._thresholds.keep_alive:
                        rec.votes = 0
                        rec.vote_name = None
                        rec.candidate_name = None
                        rec.candidate_profile_id = None
                        transitioned = self._transition_locked(rec, IdentityState.UNKNOWN, reason="below_keep_alive")
                return ObserveResult(
                    snapshot=self._snapshot_locked(rec),
                    transitioned=transitioned,
                )

            # Candidate / vote accumulation (not confirmation).
            name = evidence.best_name
            if rec.vote_name and rec.vote_name.casefold() == name.casefold():
                rec.votes += 1
            else:
                rec.vote_name = name
                rec.votes = 1
            rec.candidate_name = name
            rec.candidate_profile_id = evidence.best_profile_id

            if rec.state == IdentityState.UNKNOWN:
                transitioned = self._transition_locked(rec, IdentityState.CANDIDATE, reason="above_candidate")

            # Strong recognition + votes → await conversational confirmation.
            # Never auto-confirm here.
            released_conflict = (
                rec.state == IdentityState.CONFLICTED
                and rec.registry_conflict_profile_id is not None
                and rec.registry_conflict_profile_id == evidence.best_profile_id
                and self.registry.owner(rec.registry_conflict_profile_id) is None
            )
            if (
                evidence.above_strong
                and rec.votes >= self._thresholds.required_votes
                and (
                    released_conflict
                    or rec.state
                    in {
                        IdentityState.CANDIDATE,
                        IdentityState.UNKNOWN,
                        IdentityState.AWAITING_CONFIRMATION,
                    }
                )
            ):
                claim = self.registry.claim(evidence.best_profile_id or -1, evidence.track_id)
                if not claim.ok:
                    transitioned = (
                        self._transition_locked(rec, IdentityState.CONFLICTED, reason="registry_exclusive")
                        or transitioned
                    )
                    return ObserveResult(
                        snapshot=self._snapshot_locked(rec),
                        transitioned=transitioned,
                        rejected_reason=claim.reason,
                    )
                if rec.state != IdentityState.AWAITING_CONFIRMATION:
                    transitioned = (
                        self._transition_locked(
                            rec,
                            IdentityState.AWAITING_CONFIRMATION,
                            reason="strong_votes",
                        )
                        or transitioned
                    )
                if evidence.best_profile_id is not None:
                    prompt = ConfirmationQueue.recognize_prompt(name)
                    queued = self.confirmations.enqueue_recognize(
                        ConfirmationRequest(
                            track_id=evidence.track_id,
                            appearance_generation=evidence.appearance_generation,
                            candidate_name=name,
                            candidate_profile_id=evidence.best_profile_id,
                            similarity=evidence.best_similarity or 0.0,
                            prompt=prompt,
                        )
                    )

            return ObserveResult(
                snapshot=self._snapshot_locked(rec),
                transitioned=transitioned,
                queued_confirmation=queued,
            )

    def confirm(
        self,
        result: ConfirmationResult,
        *,
        speaker_attribution_reliable: bool = False,
    ) -> TrackIdentitySnapshot | None:
        """Apply conversational yes/no. Spoken name binding requires reliable attribution."""
        with self._lock:
            rec = self._tracks.get(result.track_id)
            if rec is None:
                return None
            if result.appearance_generation != rec.appearance_generation:
                return self._snapshot_locked(rec)
            if result.outcome == ConfirmationOutcome.YES:
                if result.candidate_profile_id < 0:
                    # Name ask — require reliable speaker attribution to bind.
                    if not speaker_attribution_reliable or not result.spoken_name:
                        logger.info(
                            "Name ask for track=%s deferred: attribution unreliable",
                            result.track_id,
                        )
                        return self._snapshot_locked(rec)
                    # Persistent enroll is caller's responsibility with consent.
                    return self._snapshot_locked(rec)
                return self._assign_confirmed_locked(
                    rec,
                    profile_id=result.candidate_profile_id,
                    name=result.candidate_name,
                    source="conversational_yes",
                )
            if result.outcome == ConfirmationOutcome.NO:
                if rec.candidate_profile_id is not None:
                    self.registry.release(rec.candidate_profile_id, rec.track_id)
                rec.candidate_profile_id = None
                rec.candidate_name = None
                rec.votes = 0
                rec.vote_name = None
                self._transition_locked(rec, IdentityState.UNKNOWN, reason="user_said_no")
                return self._snapshot_locked(rec)
            if result.outcome == ConfirmationOutcome.CLARIFY:
                return self._snapshot_locked(rec)
            return self._snapshot_locked(rec)

    def assign_confirmed(
        self,
        track_id: int,
        *,
        appearance_generation: int,
        profile_id: int,
        name: str,
        source: str,
    ) -> TrackIdentitySnapshot | None:
        """Explicit confirmed assignment (dashboard / consent enroll / verified intro).

        All paths must call this (or ``confirm``) — no bypass via anon re-ID.

        Unlike delayed embedding ``observe()``, explicit enroll adopts the caller's
        appearance_generation (anon re-ID can leave the manager ahead of the track).
        """
        with self._lock:
            rec = self._tracks.get(track_id)
            if rec is None:
                rec = _TrackRecord(track_id=track_id, appearance_generation=appearance_generation)
                self._tracks[track_id] = rec
            elif appearance_generation != rec.appearance_generation:
                # User/dashboard intent wins over a stale manager generation.
                self._invalidate_locked(rec, reason="assign_resync_generation")
                rec.appearance_generation = appearance_generation
            return self._assign_confirmed_locked(rec, profile_id=profile_id, name=name, source=source)

    def mark_temporarily_lost(self, track_id: int) -> None:
        """Move a CONFIRMED track to TEMPORARILY_LOST when it leaves view."""
        with self._lock:
            rec = self._tracks.get(track_id)
            if rec is None or rec.state != IdentityState.CONFIRMED:
                return
            self._transition_locked(rec, IdentityState.TEMPORARILY_LOST, reason="left_view")

    def reacquire_confirmed(self, track_id: int, *, appearance_generation: int, profile_id: int, name: str) -> bool:
        """Restore CONFIRMED after TEMPORARILY_LOST only if registry allows and gen matches."""
        with self._lock:
            rec = self._tracks.get(track_id)
            if rec is None or rec.state != IdentityState.TEMPORARILY_LOST:
                return False
            if appearance_generation != rec.appearance_generation:
                return False
            claim = self.registry.claim(profile_id, track_id)
            if not claim.ok:
                self._transition_locked(rec, IdentityState.CONFLICTED, reason="reacquire_blocked")
                return False
            rec.confirmed_profile_id = profile_id
            rec.confirmed_name = name
            self._transition_locked(rec, IdentityState.CONFIRMED, reason="reacquired")
            return True

    def set_continuity(self, track_id: int, ok: bool) -> None:
        """Record physical continuity for track_id; losing it invalidates the identity."""
        with self._lock:
            rec = self._tracks.get(track_id)
            if rec is None:
                return
            rec.continuity_ok = ok
            if not ok:
                self._invalidate_locked(rec, reason="continuity_flag_false")

    def _assign_confirmed_locked(
        self,
        rec: _TrackRecord,
        *,
        profile_id: int,
        name: str,
        source: str,
    ) -> TrackIdentitySnapshot | None:
        claim = self.registry.claim(profile_id, rec.track_id)
        if not claim.ok:
            self._transition_locked(rec, IdentityState.CONFLICTED, reason="assign_exclusive")
            logger.info(
                "assign_confirmed rejected track=%s name=%s: %s",
                rec.track_id,
                name,
                claim.reason,
            )
            return self._snapshot_locked(rec)
        # Release any other profile this track held.
        for pid in list(self.registry.profiles_for_track(rec.track_id)):
            if pid != profile_id:
                self.registry.release(pid, rec.track_id)
        rec.confirmed_profile_id = profile_id
        rec.confirmed_name = name
        rec.candidate_profile_id = profile_id
        rec.candidate_name = name
        rec.confirmation_source = source
        rec.votes = self._thresholds.required_votes
        rec.vote_name = name
        self._transition_locked(rec, IdentityState.CONFIRMED, reason=source)
        self.confirmations.cancel_track(rec.track_id)
        logger.info(
            "Confirmed track=%s as %s (profile=%s source=%s)",
            rec.track_id,
            name,
            profile_id,
            source,
        )
        return self._snapshot_locked(rec)

    def _invalidate_locked(self, rec: _TrackRecord, *, reason: str) -> None:
        if rec.confirmed_profile_id is not None:
            self.registry.release(rec.confirmed_profile_id, rec.track_id)
        if rec.candidate_profile_id is not None and rec.candidate_profile_id != rec.confirmed_profile_id:
            self.registry.release(rec.candidate_profile_id, rec.track_id)
        rec.confirmed_profile_id = None
        rec.confirmed_name = None
        rec.candidate_profile_id = None
        rec.candidate_name = None
        rec.votes = 0
        rec.vote_name = None
        rec.confirmation_source = None
        rec.continuity_ok = True
        if rec.state != IdentityState.UNKNOWN:
            self._transition_locked(rec, IdentityState.UNKNOWN, reason=reason)

    def _transition_locked(self, rec: _TrackRecord, new_state: IdentityState, *, reason: str) -> bool:
        old = rec.state
        if old == new_state:
            return False
        allowed = ALLOWED_TRANSITIONS.get(old, frozenset())
        if new_state not in allowed:
            logger.error(
                "Illegal identity transition %s → %s (track=%s reason=%s)",
                old,
                new_state,
                rec.track_id,
                reason,
            )
            raise ValueError(f"Illegal identity transition {old} → {new_state}")
        rec.state = new_state
        rec.registry_conflict_profile_id = rec.candidate_profile_id if reason == "registry_exclusive" else None
        logger.info(
            "identity_transition track=%s %s→%s reason=%s",
            rec.track_id,
            old.value,
            new_state.value,
            reason,
        )
        return True

    def _snapshot_locked(self, rec: _TrackRecord) -> TrackIdentitySnapshot:
        reserved = None
        if rec.candidate_profile_id is not None:
            reserved = self.registry.owner(rec.candidate_profile_id)
        elif rec.confirmed_profile_id is not None:
            reserved = self.registry.owner(rec.confirmed_profile_id)
        return TrackIdentitySnapshot(
            track_id=rec.track_id,
            appearance_generation=rec.appearance_generation,
            state=rec.state,
            candidate_profile_id=rec.candidate_profile_id,
            candidate_name=rec.candidate_name,
            confirmed_profile_id=rec.confirmed_profile_id,
            confirmed_name=rec.confirmed_name,
            best_similarity=rec.best_similarity,
            second_similarity=rec.second_similarity,
            margin=rec.margin,
            votes=rec.votes,
            confirmation_source=rec.confirmation_source,
            reserved_by_track=reserved,
            continuity_ok=rec.continuity_ok,
        )
