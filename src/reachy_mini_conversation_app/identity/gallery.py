"""Template retrieval, gallery audit, and safe quarantine (no automatic deletion)."""

from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator
from contextlib import contextmanager

import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app.face_embeddings import FACE_MODEL
from reachy_mini_conversation_app.identity.matcher import cosine_similarity, pairwise_cosine_matrix
from reachy_mini_conversation_app.identity.types import GalleryTemplateInfo

logger = logging.getLogger(__name__)

# Templates whose mean similarity to siblings falls below this are flagged suspicious.
# Mean (not min) avoids cascading false positives when one outlier exists in the set.
# Does not imply a different person — only that review is warranted.
_OUTLIER_MEAN_SIB = 0.40


@dataclass(frozen=True)
class GalleryAuditReport:
    """Read-only contamination / cohesion report for one database."""

    database_path: str
    profiles: list[dict[str, Any]]
    templates: list[GalleryTemplateInfo]
    suspicious_vector_ids: list[int]
    cross_profile_max: list[dict[str, Any]]
    provenance_note: str
    generated_at_ms: int


class FaceGallery:
    """Read templates and manage quarantine without deleting rows."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)

    @contextmanager
    def _connect(self, *, readonly: bool = False) -> Iterator[sqlite3.Connection]:
        if readonly:
            uri = f"file:{self.database_path}?mode=ro"
            connection = sqlite3.connect(uri, uri=True)
        else:
            connection = sqlite3.connect(self.database_path)
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            if not readonly:
                connection.commit()
        except Exception:
            if not readonly:
                connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def ensure_schema(connection: sqlite3.Connection) -> None:
        """Additive columns + quarantine log. Never drops existing templates."""
        cols = {str(row[1]) for row in connection.execute("PRAGMA table_info(face_vectors)")}
        if "trusted" not in cols:
            connection.execute(
                "ALTER TABLE face_vectors ADD COLUMN trusted INTEGER NOT NULL DEFAULT 1"
            )
        if "quarantined" not in cols:
            connection.execute(
                "ALTER TABLE face_vectors ADD COLUMN quarantined INTEGER NOT NULL DEFAULT 0"
            )
        if "source" not in cols:
            # legacy_or_unverified: no enrollment vs reinforce provenance was stored historically
            connection.execute(
                "ALTER TABLE face_vectors ADD COLUMN source TEXT NOT NULL DEFAULT 'legacy_or_unverified'"
            )
        if "created_at" not in cols:
            connection.execute("ALTER TABLE face_vectors ADD COLUMN created_at INTEGER")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS face_vector_quarantine_log (
                id INTEGER PRIMARY KEY,
                vector_id INTEGER NOT NULL,
                profile_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at INTEGER NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS face_learning_candidates (
                id INTEGER PRIMARY KEY,
                profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                embedding BLOB NOT NULL,
                model TEXT NOT NULL,
                similarity REAL NOT NULL,
                track_id INTEGER,
                appearance_generation INTEGER,
                quality_ok INTEGER NOT NULL DEFAULT 0,
                consent_ok INTEGER NOT NULL DEFAULT 0,
                continuity_ok INTEGER NOT NULL DEFAULT 0,
                conflict_free INTEGER NOT NULL DEFAULT 0,
                diversity_ok INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at INTEGER NOT NULL
            )
            """
        )

    def load_active_templates(
        self, *, include_quarantined: bool = False
    ) -> list[tuple[int, int, str, NDArray[np.float32], str]]:
        """Return (vector_id, profile_id, name, embedding, source) for matching."""
        with self._connect(readonly=True) as connection:
            cols = {str(row[1]) for row in connection.execute("PRAGMA table_info(face_vectors)")}
            has_meta = "quarantined" in cols and "source" in cols
            if has_meta:
                q = (
                    "SELECT face_vectors.id, profiles.id, profiles.name, face_vectors.embedding, "
                    "COALESCE(face_vectors.source, 'legacy_or_unverified') "
                    "FROM face_vectors JOIN profiles ON profiles.id = face_vectors.profile_id "
                    "WHERE face_vectors.model = ?"
                )
                if not include_quarantined:
                    q += " AND COALESCE(face_vectors.quarantined, 0) = 0"
            else:
                q = (
                    "SELECT face_vectors.id, profiles.id, profiles.name, face_vectors.embedding, "
                    "'legacy_or_unverified' "
                    "FROM face_vectors JOIN profiles ON profiles.id = face_vectors.profile_id "
                    "WHERE face_vectors.model = ?"
                )
            rows = connection.execute(q, (FACE_MODEL,)).fetchall()
        out: list[tuple[int, int, str, NDArray[np.float32], str]] = []
        for vid, pid, name, blob, source in rows:
            vec = np.frombuffer(blob, dtype=np.float32)
            out.append((int(vid), int(pid), str(name), vec, str(source)))
        return out

    def score_probe(
        self, embedding: NDArray[np.floating]
    ) -> list[tuple[int, str, float]]:
        """Best template similarity per profile (active, non-quarantined only)."""
        probe = np.asarray(embedding, dtype=np.float32).reshape(-1)
        best: dict[int, tuple[str, float]] = {}
        for _vid, pid, name, vec, _src in self.load_active_templates():
            if vec.shape != probe.shape:
                continue
            sim = cosine_similarity(probe, vec)
            prev = best.get(pid)
            if prev is None or sim > prev[1]:
                best[pid] = (name, sim)
        return [(pid, name, sim) for pid, (name, sim) in best.items()]

    def audit(self, *, outlier_mean: float = _OUTLIER_MEAN_SIB) -> GalleryAuditReport:
        """Pairwise cohesion audit; flags suspicious templates without deleting them."""
        with self._connect(readonly=True) as connection:
            profiles = [
                {"profile_id": int(r[0]), "name": str(r[1])}
                for r in connection.execute("SELECT id, name FROM profiles ORDER BY id")
            ]
            cols = {str(row[1]) for row in connection.execute("PRAGMA table_info(face_vectors)")}
            has_meta = {"trusted", "quarantined", "source"} <= cols
            if has_meta:
                sql = """
                    SELECT face_vectors.id, profiles.id, profiles.name, face_vectors.model,
                           face_vectors.embedding,
                           COALESCE(face_vectors.trusted, 1),
                           COALESCE(face_vectors.quarantined, 0),
                           COALESCE(face_vectors.source, 'legacy_or_unverified')
                    FROM face_vectors
                    JOIN profiles ON profiles.id = face_vectors.profile_id
                    WHERE face_vectors.model = ?
                    ORDER BY profiles.id, face_vectors.id
                    """
            else:
                sql = """
                    SELECT face_vectors.id, profiles.id, profiles.name, face_vectors.model,
                           face_vectors.embedding, 1, 0, 'legacy_or_unverified'
                    FROM face_vectors
                    JOIN profiles ON profiles.id = face_vectors.profile_id
                    WHERE face_vectors.model = ?
                    ORDER BY profiles.id, face_vectors.id
                    """
            rows = connection.execute(sql, (FACE_MODEL,)).fetchall()

        by_profile: dict[int, list[tuple[int, str, NDArray[np.float32], bool, bool, str]]] = {}
        for vid, pid, name, _model, blob, trusted, quarantined, source in rows:
            vec = np.frombuffer(blob, dtype=np.float32)
            by_profile.setdefault(int(pid), []).append(
                (int(vid), str(name), vec, bool(trusted), bool(quarantined), str(source))
            )

        templates: list[GalleryTemplateInfo] = []
        suspicious: list[int] = []
        for pid, items in by_profile.items():
            vectors = [it[2] for it in items]
            matrix = pairwise_cosine_matrix(vectors) if len(vectors) > 1 else None
            for i, (vid, name, _vec, trusted, quarantined, source) in enumerate(items):
                mean_sib = min_sib = None
                note = ""
                flag = False
                if matrix is not None and len(items) > 1:
                    sib = [float(matrix[i, j]) for j in range(len(items)) if j != i]
                    mean_sib = float(sum(sib) / len(sib))
                    min_sib = float(min(sib))
                    if mean_sib < outlier_mean:
                        flag = True
                        note = (
                            f"outlier vs siblings (mean={mean_sib:.3f}, min={min_sib:.3f}); "
                            "may be reinforcement contamination — review, do not auto-delete"
                        )
                if source == "legacy_or_unverified" and flag:
                    note += "; no enrollment vs reinforce provenance available"
                if flag:
                    suspicious.append(vid)
                templates.append(
                    GalleryTemplateInfo(
                        vector_id=vid,
                        profile_id=pid,
                        profile_name=name,
                        model=FACE_MODEL,
                        trusted=trusted and not quarantined,
                        quarantined=quarantined,
                        source=source,
                        mean_similarity_to_siblings=mean_sib,
                        min_similarity_to_siblings=min_sib,
                        suspicious=flag,
                        note=note,
                    )
                )

        cross: list[dict[str, Any]] = []
        pids = list(by_profile.keys())
        for i in range(len(pids)):
            for j in range(i + 1, len(pids)):
                a, b = by_profile[pids[i]], by_profile[pids[j]]
                best = -1.0
                pair: tuple[int, int] | None = None
                for va in a:
                    for vb in b:
                        s = cosine_similarity(va[2], vb[2])
                        if s > best:
                            best = s
                            pair = (va[0], vb[0])
                cross.append(
                    {
                        "profile_a": pids[i],
                        "name_a": a[0][1],
                        "profile_b": pids[j],
                        "name_b": b[0][1],
                        "max_similarity": best,
                        "vector_pair": pair,
                    }
                )

        return GalleryAuditReport(
            database_path=str(self.database_path),
            profiles=profiles,
            templates=templates,
            suspicious_vector_ids=suspicious,
            cross_profile_max=cross,
            provenance_note=(
                "Historical face_vectors rows have no enrollment vs automatic-reinforce "
                "provenance. All pre-migration templates are source=legacy_or_unverified. "
                "Quarantine excludes vectors from matching without deleting them."
            ),
            generated_at_ms=int(time.time() * 1000),
        )

    def quarantine(
        self, vector_id: int, *, reason: str, actor: str = "manual_review"
    ) -> bool:
        """Mark a template quarantined (excluded from matching). Does not delete."""
        reason = " ".join(reason.split()).strip() or "manual_review"
        with self._connect(readonly=False) as connection:
            self.ensure_schema(connection)
            row = connection.execute(
                "SELECT profile_id, quarantined FROM face_vectors WHERE id = ?",
                (vector_id,),
            ).fetchone()
            if row is None:
                return False
            profile_id = int(row[0])
            if int(row[1] or 0) == 1:
                return True
            connection.execute(
                "UPDATE face_vectors SET quarantined = 1, trusted = 0 WHERE id = ?",
                (vector_id,),
            )
            connection.execute(
                "INSERT INTO face_vector_quarantine_log"
                "(vector_id, profile_id, action, reason, created_at) VALUES (?, ?, ?, ?, ?)",
                (vector_id, profile_id, f"quarantine:{actor}", reason, int(time.time() * 1000)),
            )
        logger.warning(
            "Quarantined face_vector id=%s profile=%s reason=%s", vector_id, profile_id, reason
        )
        return True

    def restore_from_quarantine(
        self, vector_id: int, *, reason: str = "manual_restore"
    ) -> bool:
        """Clear quarantine flag after human review. Still not auto-trusted for learning."""
        with self._connect(readonly=False) as connection:
            self.ensure_schema(connection)
            row = connection.execute(
                "SELECT profile_id FROM face_vectors WHERE id = ?", (vector_id,)
            ).fetchone()
            if row is None:
                return False
            profile_id = int(row[0])
            connection.execute(
                "UPDATE face_vectors SET quarantined = 0 WHERE id = ?",
                (vector_id,),
            )
            connection.execute(
                "INSERT INTO face_vector_quarantine_log"
                "(vector_id, profile_id, action, reason, created_at) VALUES (?, ?, ?, ?, ?)",
                (
                    vector_id,
                    profile_id,
                    "restore",
                    reason,
                    int(time.time() * 1000),
                ),
            )
        logger.info("Restored face_vector id=%s from quarantine", vector_id)
        return True

    def quarantine_suspicious(self, *, dry_run: bool = True) -> list[int]:
        """Quarantine audit-flagged outliers. Default dry_run — never auto-delete."""
        report = self.audit()
        ids = list(report.suspicious_vector_ids)
        if dry_run:
            return ids
        for vid in ids:
            self.quarantine(
                vid,
                reason="audit_outlier_mean_or_min_sibling",
                actor="gallery_audit",
            )
        return ids

    @staticmethod
    def _ensure_columns_exist(connection: sqlite3.Connection) -> None:
        """No-op when columns missing (readonly audit still works via COALESCE defaults)."""
        # Writing schema requires write connection; readonly path uses COALESCE.
        _ = connection
