"""Consent-gated continual learning. Automatic reinforcement stays disabled by default.

Learned candidates are stored separately from trusted enrollment references.
A learned template must never independently authorize additional learning.
"""

from __future__ import annotations
import time
import logging
import sqlite3
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app.face_embeddings import FACE_MODEL
from reachy_mini_conversation_app.identity.config import RecognitionThresholds
from reachy_mini_conversation_app.identity.gallery import FaceGallery
from reachy_mini_conversation_app.identity.matcher import cosine_similarity


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LearningDecision:
    """Outcome of a learning attempt (never mutates trusted gallery on reject)."""

    accepted: bool
    reason: str
    candidate_id: int | None = None
    similarity_to_trusted: float | None = None


class ContinualLearningGate:
    """Evaluate and optionally stage learning candidates.

    Ownership: caller holds IdentityManager lock; this class does not hold
    inference locks. Database I/O is short and does not call ArcFace.
    """

    def __init__(
        self,
        database_path: str | Path,
        *,
        enabled: bool = False,
        thresholds: RecognitionThresholds | None = None,
    ) -> None:
        """Bind the learning gate to the gallery database; it stays inactive unless enabled."""
        self.database_path = Path(database_path)
        self.enabled = enabled
        self.thresholds = thresholds
        self._gallery = FaceGallery(self.database_path)

    def evaluate(
        self,
        *,
        profile_id: int,
        embedding: NDArray[np.floating],
        similarity: float,
        confirmed: bool,
        consent: bool,
        continuity_ok: bool,
        conflict_free: bool,
        quality_ok: bool,
        diversity_ok: bool,
        track_id: int | None = None,
        appearance_generation: int | None = None,
        stage: bool = True,
    ) -> LearningDecision:
        """Reject unless all safeguards pass. Stages candidate; does not promote to trusted."""
        if not self.enabled:
            return LearningDecision(False, "learning_disabled_by_default")
        if not confirmed:
            return LearningDecision(False, "identity_not_confirmed")
        if not consent:
            return LearningDecision(False, "biometric_consent_required")
        if not continuity_ok:
            return LearningDecision(False, "track_continuity_uncertain")
        if not conflict_free:
            return LearningDecision(False, "competing_identity_conflict")
        if not quality_ok:
            return LearningDecision(False, "face_crop_quality_insufficient")
        if not diversity_ok:
            return LearningDecision(False, "appearance_not_diverse_enough")
        floor = self.thresholds.learning if self.thresholds is not None else 0.80
        if similarity < floor:
            return LearningDecision(
                False,
                f"below_learning_threshold_{floor}",
                similarity_to_trusted=similarity,
            )

        # Agreement with trusted enrollment references only (exclude learned/quarantined).
        trusted_sim = self._best_trusted_similarity(profile_id, embedding)
        if trusted_sim is None:
            return LearningDecision(False, "no_trusted_enrollment_references")
        if trusted_sim < floor:
            return LearningDecision(
                False,
                "disagrees_with_trusted_references",
                similarity_to_trusted=trusted_sim,
            )
        if not stage:
            return LearningDecision(
                True,
                "would_stage",
                similarity_to_trusted=trusted_sim,
            )

        candidate_id = self._stage_candidate(
            profile_id=profile_id,
            embedding=embedding,
            similarity=float(trusted_sim),
            track_id=track_id,
            appearance_generation=appearance_generation,
            quality_ok=quality_ok,
            consent_ok=consent,
            continuity_ok=continuity_ok,
            conflict_free=conflict_free,
            diversity_ok=diversity_ok,
        )
        logger.info(
            "Staged learning candidate id=%s profile=%s sim=%.3f (not trusted)",
            candidate_id,
            profile_id,
            trusted_sim,
        )
        return LearningDecision(
            True,
            "staged_pending_review",
            candidate_id=candidate_id,
            similarity_to_trusted=trusted_sim,
        )

    def _best_trusted_similarity(self, profile_id: int, embedding: NDArray[np.floating]) -> float | None:
        probe = np.asarray(embedding, dtype=np.float32).reshape(-1)
        best: float | None = None
        for vid, pid, _name, vec, source in self._gallery.load_active_templates():
            if pid != profile_id:
                continue
            # Only enrollment / restored-trusted sources authorize learning agreement.
            if source not in {"enrollment", "trusted_review", "legacy_or_unverified"}:
                continue
            # legacy_or_unverified may be contaminated — require higher bar via floor only.
            if vec.shape != probe.shape:
                continue
            sim = cosine_similarity(probe, vec)
            if best is None or sim > best:
                best = sim
        return best

    def _stage_candidate(
        self,
        *,
        profile_id: int,
        embedding: NDArray[np.floating],
        similarity: float,
        track_id: int | None,
        appearance_generation: int | None,
        quality_ok: bool,
        consent_ok: bool,
        continuity_ok: bool,
        conflict_free: bool,
        diversity_ok: bool,
    ) -> int:
        face = np.asarray(embedding, dtype=np.float32).reshape(-1)
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            FaceGallery.ensure_schema(connection)
            cur = connection.execute(
                """
                INSERT INTO face_learning_candidates(
                    profile_id, embedding, model, similarity, track_id,
                    appearance_generation, quality_ok, consent_ok, continuity_ok,
                    conflict_free, diversity_ok, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    profile_id,
                    face.tobytes(),
                    FACE_MODEL,
                    similarity,
                    track_id,
                    appearance_generation,
                    int(quality_ok),
                    int(consent_ok),
                    int(continuity_ok),
                    int(conflict_free),
                    int(diversity_ok),
                    int(time.time() * 1000),
                ),
            )
            connection.commit()
            return int(cur.lastrowid)  # type: ignore[arg-type]  # lastrowid is set by the INSERT just executed
        finally:
            connection.close()
