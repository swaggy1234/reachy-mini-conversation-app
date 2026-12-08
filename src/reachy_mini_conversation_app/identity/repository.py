"""Local face profiles, optional voice templates, and per-person conversation memory."""

import time
import uuid
import logging
import sqlite3
import threading
from typing import Any, Iterator
from pathlib import Path
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app.memory import MemoryFact, ForgetMemoryResult, normalize_memory_text
from reachy_mini_conversation_app.face_embeddings import (
    FACE_MODEL,
    FACE_MATCH_MARGIN,
    FACE_TEMPLATE_LIMIT,
    FACE_REINFORCE_THRESHOLD,
    FACE_SIMILARITY_THRESHOLD,
    FaceEncoder,
)


logger = logging.getLogger(__name__)


_SPEAKER_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
_VOICE_SIMILARITY_THRESHOLD = 0.35
_VOICE_SAMPLE_RATE = 16_000
_MIN_VOICE_SECONDS = 2.0


@dataclass(frozen=True)
class FaceMatch:
    """One confident match against the current face model."""

    profile_id: int
    name: str
    similarity: float


class IdentityStoreError(RuntimeError):
    """Raised when local identity data cannot be used safely."""


class LocalIdentityStore:
    """Persist named embeddings and isolated memories in the app instance directory."""

    def __init__(self, instance_path: str | Path) -> None:
        """Open the local database without loading inference models."""
        self.root = Path(instance_path)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)
        self.database_path = self.root / "guest_profiles.sqlite3"
        self.model_path = self.root / "models" / "spkrec-ecapa-voxceleb"
        self.model_path.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._lock = threading.RLock()
        self._face_encoder = FaceEncoder(self.root / "models" / "faces")
        self._face_model_lock = threading.Lock()
        self._speaker_classifier: Any = None
        self._speaker_classifier_lock = threading.Lock()

        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS profiles (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    voice_embedding BLOB NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS face_samples (
                    id INTEGER PRIMARY KEY,
                    profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                    image BLOB NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS face_vectors (id INTEGER PRIMARY KEY, "
                "profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE, embedding BLOB NOT NULL)"
            )
            _ensure_face_schema(connection)
            for table in ("person_facts", "person_utterances"):
                connection.execute(
                    f"CREATE TABLE IF NOT EXISTS {table} (id TEXT PRIMARY KEY, "
                    "profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE, "
                    "text TEXT NOT NULL, created_at INTEGER NOT NULL)"
                )
            # Quarantine / learning tables (additive; never deletes existing vectors).
            from reachy_mini_conversation_app.identity.gallery import FaceGallery

            FaceGallery.ensure_schema(connection)
        self.database_path.chmod(0o600)

    def has_voice_profiles(self) -> bool:
        """Return whether local voice templates are available for matching."""
        with self._connect() as connection:
            row = connection.execute("SELECT 1 FROM profiles WHERE length(voice_embedding) > 0 LIMIT 1").fetchone()
        return row is not None

    def has_face_profiles(self) -> bool:
        """Return whether the current face model has enrolled vectors."""
        with self._connect() as connection:
            row = connection.execute("SELECT 1 FROM face_vectors WHERE model = ? LIMIT 1", (FACE_MODEL,)).fetchone()
        return row is not None

    def has_current_face_profile(self, name: str) -> bool:
        """Return whether this name still has vectors for the active face model."""
        clean = " ".join(name.split()).strip()
        if not clean:
            return False
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM profiles JOIN face_vectors ON profiles.id = face_vectors.profile_id "
                "WHERE profiles.name = ? AND face_vectors.model = ? LIMIT 1",
                (clean, FACE_MODEL),
            ).fetchone()
        return row is not None

    def has_legacy_face_vectors(self) -> bool:
        """Return whether older, incompatible face vectors are still stored."""
        with self._connect() as connection:
            row = connection.execute("SELECT 1 FROM face_vectors WHERE model != ? LIMIT 1", (FACE_MODEL,)).fetchone()
        return row is not None

    def profile_id(self, name: str) -> int | None:
        """Return the stable id for a stored name."""
        with self._connect() as connection:
            row = connection.execute("SELECT id FROM profiles WHERE name = ?", (name,)).fetchone()
        return None if row is None else int(row[0])

    def embed_face(self, face_crop: NDArray[np.uint8]) -> NDArray[np.float32]:
        """Extract a face vector without blocking the detector or movement worker."""
        try:
            with self._face_model_lock:
                return self._face_encoder.encode(face_crop)
        except Exception as exc:
            raise IdentityStoreError(f"Face embedding unavailable: {exc}") from exc

    def enroll(
        self,
        name: str,
        face_crop: NDArray[np.uint8],
        voice_embedding: NDArray[np.float32] | None = None,
        *,
        face_embedding: NDArray[np.float32] | None = None,
    ) -> None:
        """Save a named face vector and an optional explicitly enrolled voice template."""
        clean_name = " ".join(name.split()).strip()
        if not clean_name or len(clean_name) > 80:
            raise IdentityStoreError("Choose a name between 1 and 80 characters.")
        face = self.embed_face(face_crop) if face_embedding is None else _normalise_embedding(face_embedding)
        voice = _normalise_embedding(voice_embedding) if voice_embedding is not None else None
        seen = int(time.time() * 1000)
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT id, voice_embedding FROM profiles WHERE name = ?", (clean_name,)
            ).fetchone()
            if row is None:
                cursor = connection.execute(
                    "INSERT INTO profiles(name, voice_embedding, first_seen, last_seen) VALUES (?, ?, ?, ?)",
                    (clean_name, voice.tobytes() if voice is not None else b"", seen, seen),
                )
                if cursor.lastrowid is None:
                    raise IdentityStoreError("Could not create the profile")
                profile_id = cursor.lastrowid
            else:
                profile_id = int(row[0])
                samples = connection.execute(
                    "SELECT embedding FROM face_vectors WHERE profile_id = ? AND model = ?",
                    (profile_id, FACE_MODEL),
                ).fetchall()
                compatible = [
                    np.frombuffer(sample[0], dtype=np.float32)
                    for sample in samples
                    if np.frombuffer(sample[0], dtype=np.float32).shape == face.shape
                ]
                if (
                    compatible
                    and max(float(np.dot(face, vector)) for vector in compatible) < FACE_SIMILARITY_THRESHOLD
                ):
                    raise IdentityStoreError("That name already belongs to a different face; choose a distinct name.")
                if voice is not None:
                    previous = np.frombuffer(row[1], dtype=np.float32)
                    merged = _normalise_embedding(previous + voice) if previous.size == voice.size else voice
                    connection.execute(
                        "UPDATE profiles SET voice_embedding = ? WHERE id = ?", (merged.tobytes(), profile_id)
                    )
                connection.execute(
                    "UPDATE profiles SET last_seen = ?, first_seen = COALESCE(first_seen, ?) WHERE id = ?",
                    (seen, seen, profile_id),
                )
            connection.execute(
                "INSERT INTO face_vectors(profile_id, embedding, model, trusted, quarantined, source, created_at) "
                "VALUES (?, ?, ?, 1, 0, 'enrollment', ?)",
                (profile_id, face.tobytes(), FACE_MODEL, seen),
            )
            connection.execute(
                "DELETE FROM face_vectors WHERE profile_id = ? AND model = ? AND id NOT IN "
                "(SELECT id FROM face_vectors WHERE profile_id = ? AND model = ? ORDER BY id DESC LIMIT ?)",
                (profile_id, FACE_MODEL, profile_id, FACE_MODEL, FACE_TEMPLATE_LIMIT),
            )

    def similarity_to_name(self, name: str, embedding: NDArray[np.float32]) -> float | None:
        """Best cosine similarity of an embedding against one named profile's ArcFace vectors."""
        clean = " ".join(name.split()).strip()
        if not clean:
            return None
        candidate = _normalise_embedding(embedding)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT face_vectors.embedding FROM profiles "
                "JOIN face_vectors ON profiles.id = face_vectors.profile_id "
                "WHERE profiles.name = ? AND face_vectors.model = ? "
                "AND COALESCE(face_vectors.quarantined, 0) = 0",
                (clean, FACE_MODEL),
            ).fetchall()
        best = None
        for (stored,) in rows:
            vector = np.frombuffer(stored, dtype=np.float32)
            if vector.shape != candidate.shape:
                continue
            score = float(np.dot(candidate, vector))
            if best is None or score > best:
                best = score
        return best

    def reinforce_face(
        self,
        name: str,
        embedding: NDArray[np.float32],
        *,
        min_similarity: float | None = None,
    ) -> bool:
        """Append a live face vector when it clearly matches an existing named profile.

        Used for continuous template learning. Rejects weak crops so a stranger cannot
        poison someone else's gallery.
        """
        clean = " ".join(name.split()).strip()
        if not clean:
            return False
        face = _normalise_embedding(embedding)
        floor = FACE_REINFORCE_THRESHOLD if min_similarity is None else float(min_similarity)
        with self._lock, self._connect() as connection:
            row = connection.execute("SELECT id FROM profiles WHERE name = ?", (clean,)).fetchone()
            if row is None:
                return False
            profile_id = int(row[0])
            samples = connection.execute(
                "SELECT embedding FROM face_vectors WHERE profile_id = ? AND model = ?",
                (profile_id, FACE_MODEL),
            ).fetchall()
            compatible = [
                np.frombuffer(sample[0], dtype=np.float32)
                for sample in samples
                if np.frombuffer(sample[0], dtype=np.float32).shape == face.shape
            ]
            if not compatible:
                return False
            best = max(float(np.dot(face, vector)) for vector in compatible)
            if best < floor:
                return False
            connection.execute(
                "INSERT INTO face_vectors(profile_id, embedding, model, trusted, quarantined, source, created_at) "
                "VALUES (?, ?, ?, 0, 0, 'automatic_reinforce', ?)",
                (profile_id, face.tobytes(), FACE_MODEL, int(time.time() * 1000)),
            )
            connection.execute(
                "DELETE FROM face_vectors WHERE profile_id = ? AND model = ? AND id NOT IN "
                "(SELECT id FROM face_vectors WHERE profile_id = ? AND model = ? ORDER BY id DESC LIMIT ?)",
                (profile_id, FACE_MODEL, profile_id, FACE_MODEL, FACE_TEMPLATE_LIMIT),
            )
            connection.execute(
                "UPDATE profiles SET last_seen = ? WHERE id = ?",
                (int(time.time() * 1000), profile_id),
            )
        logger.info("Reinforced face template for %s (sim=%.2f)", clean, best)
        return True

    def forget(self, name: str) -> bool:
        """Delete the face, optional voice, notes, and facts for one person."""
        with self._lock, self._connect() as connection:
            return connection.execute("DELETE FROM profiles WHERE name = ?", (name.strip(),)).rowcount > 0

    def list_face_samples(self, profile_id: int) -> list[dict[str, Any]]:
        """One profile's face templates (metadata, no embeddings) with each one's mean similarity to its siblings."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, embedding, model, source, trusted, quarantined, created_at FROM face_vectors "
                "WHERE profile_id = ? ORDER BY created_at, id",
                (int(profile_id),),
            ).fetchall()
        current = [
            (int(r[0]), _normalise_embedding(np.frombuffer(r[1], dtype=np.float32)))
            for r in rows
            if r[2] == FACE_MODEL
        ]
        # A template far below its siblings may be someone else's face saved under this name.
        sims: dict[int, float] = {}
        if len(current) > 1:
            matrix = np.stack([vector for _, vector in current])
            gram = matrix @ matrix.T
            for i, (sample_id, _) in enumerate(current):
                sims[sample_id] = float((gram[i].sum() - gram[i, i]) / (len(current) - 1))
        return [
            {
                "sample_id": int(r[0]),
                "model": str(r[2]),
                "source": str(r[3] or ""),
                "trusted": bool(r[4]),
                "quarantined": bool(r[5]),
                "created_ms": int(r[6]) if r[6] is not None else None,
                "current_model": r[2] == FACE_MODEL,
                "similarity_to_others": sims.get(int(r[0])),
            }
            for r in rows
        ]

    def delete_face_sample(self, sample_id: int) -> bool:
        """Delete one face template; the profile and its other templates stay."""
        with self._lock, self._connect() as connection:
            return connection.execute("DELETE FROM face_vectors WHERE id = ?", (int(sample_id),)).rowcount > 0

    def profile_name(self, profile_id: int) -> str | None:
        """Return the name stored for a profile id, or None."""
        with self._connect() as connection:
            row = connection.execute("SELECT name FROM profiles WHERE id = ?", (int(profile_id),)).fetchone()
        return str(row[0]) if row else None

    def list_profile_summaries(self) -> list[dict[str, Any]]:
        """Read-only profile browser rows (no embeddings, images, or audio)."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    profiles.id,
                    profiles.name,
                    profiles.first_seen,
                    profiles.last_seen,
                    length(profiles.voice_embedding) > 0 AS has_voice,
                    (
                        SELECT COUNT(*) FROM face_vectors
                        WHERE face_vectors.profile_id = profiles.id AND face_vectors.model = ?
                    ) AS face_templates,
                    (
                        SELECT COUNT(*) FROM face_vectors
                        WHERE face_vectors.profile_id = profiles.id AND face_vectors.model != ?
                    ) AS legacy_face_templates,
                    (SELECT COUNT(*) FROM person_facts WHERE person_facts.profile_id = profiles.id) AS fact_count,
                    (SELECT COUNT(*) FROM person_utterances WHERE person_utterances.profile_id = profiles.id) AS utterance_count
                FROM profiles
                ORDER BY profiles.name COLLATE NOCASE
                """,
                (FACE_MODEL, FACE_MODEL),
            ).fetchall()
        summaries: list[dict[str, Any]] = []
        for row in rows:
            profile_id = int(row[0])
            face_templates = int(row[5] or 0)
            has_voice = bool(row[4])
            enrollment = "enrolled" if face_templates > 0 else ("voice_only" if has_voice else "incomplete")
            summaries.append(
                {
                    "profile_id": profile_id,
                    "display_name": str(row[1]),
                    "first_seen_ms": int(row[2]) if row[2] is not None else None,
                    "last_seen_ms": int(row[3]) if row[3] is not None else None,
                    "has_voice_template": has_voice,
                    "face_template_count": face_templates,
                    "legacy_face_template_count": int(row[6] or 0),
                    "fact_count": int(row[7] or 0),
                    "utterance_count": int(row[8] or 0),
                    "enrollment_status": enrollment,
                    "provenance": "legacy_or_unverified",
                }
            )
        return summaries

    def list_fact_summaries(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """Read-only facts across profiles (text only; no biometric payloads)."""
        limit = max(1, min(int(limit), 200))
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT person_facts.id, profiles.id, profiles.name, person_facts.text, person_facts.created_at
                FROM person_facts
                JOIN profiles ON profiles.id = person_facts.profile_id
                ORDER BY person_facts.created_at DESC, person_facts.rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "fact_id": str(row[0]),
                "profile_id": int(row[1]),
                "display_name": str(row[2]),
                "text": str(row[3])[:500],
                "created_at_ms": int(row[4]),
                "provenance": "legacy_or_unverified",
            }
            for row in rows
        ]

    def score_face_profiles(
        self,
        *,
        embedding: NDArray[np.float32],
    ) -> list[tuple[int, str, float]]:
        """Best non-quarantined template similarity per profile (no thresholding)."""
        candidate = _normalise_embedding(embedding)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT profiles.id, profiles.name, face_vectors.embedding FROM profiles "
                "JOIN face_vectors ON profiles.id = face_vectors.profile_id "
                "WHERE face_vectors.model = ? AND COALESCE(face_vectors.quarantined, 0) = 0",
                (FACE_MODEL,),
            ).fetchall()
        scores: dict[int, tuple[str, float]] = {}
        for profile_id, name, stored in rows:
            vector = np.frombuffer(stored, dtype=np.float32)
            if vector.shape != candidate.shape:
                continue
            similarity = float(np.dot(candidate, vector))
            previous = scores.get(int(profile_id))
            if previous is None or similarity > previous[1]:
                scores[int(profile_id)] = (str(name), similarity)
        return [(pid, name, sim) for pid, (name, sim) in scores.items()]

    def match_face(
        self,
        face_crop: NDArray[np.uint8],
        *,
        embedding: NDArray[np.float32] | None = None,
    ) -> FaceMatch | None:
        """Match one face against the current model, rejecting weak or ambiguous scores.

        Pass a precomputed ``embedding`` to avoid a second ArcFace forward (recognition
        path already embeds for anonymous re-ID). Prefer IdentityManager for assignment.
        """
        candidate = embedding if embedding is not None else self.embed_face(face_crop)
        score_list = self.score_face_profiles(embedding=candidate)
        ranked = sorted(score_list, key=lambda item: item[2], reverse=True)
        if not ranked:
            return None
        best_id, best_name, best_similarity = ranked[0]
        second_similarity = ranked[1][2] if len(ranked) > 1 else None
        if best_similarity < FACE_SIMILARITY_THRESHOLD:
            logger.info(
                "Face near-miss: best=%s sim=%.3f (need >= %.2f)",
                best_name,
                best_similarity,
                FACE_SIMILARITY_THRESHOLD,
            )
            return None
        if second_similarity is not None and best_similarity - second_similarity < FACE_MATCH_MARGIN:
            logger.info(
                "Face ambiguous: %s=%.3f vs next=%.3f (need margin %.2f)",
                best_name,
                best_similarity,
                second_similarity,
                FACE_MATCH_MARGIN,
            )
            return None
        with self._lock, self._connect() as connection:
            connection.execute(
                "UPDATE profiles SET last_seen = ? WHERE id = ?",
                (int(time.time() * 1000), best_id),
            )
        return FaceMatch(best_id, best_name, best_similarity)

    def recognize_face(self, face_crop: NDArray[np.uint8]) -> str | None:
        """Return the matched name, or None when the face is unknown."""
        match = self.match_face(face_crop)
        return None if match is None else match.name

    def remember(self, name: str, text: str, *, utterance: bool = False) -> MemoryFact:
        """Store a bounded fact or dated conversation note under one profile."""
        normalized = normalize_memory_text(text)
        if not normalized:
            raise IdentityStoreError("Nothing to remember")
        table = "person_utterances" if utterance else "person_facts"
        limit = 200 if utterance else 60
        with self._lock, self._connect() as connection:
            profile = connection.execute("SELECT id FROM profiles WHERE name = ?", (name,)).fetchone()
            if profile is None:
                raise IdentityStoreError("Introduce yourself before saving personal memory")
            row = connection.execute(
                f"SELECT id, text, created_at FROM {table} WHERE profile_id = ? AND text = ? COLLATE NOCASE",
                (profile[0], normalized),
            ).fetchone()
            if row is not None and not utterance:
                return MemoryFact(str(row[0]), str(row[1]), int(row[2]))
            fact = MemoryFact(uuid.uuid4().hex, normalized, int(time.time() * 1000))
            connection.execute(
                f"INSERT INTO {table} VALUES (?, ?, ?, ?)", (fact.id, profile[0], fact.text, fact.created_at)
            )
            connection.execute(
                f"DELETE FROM {table} WHERE profile_id = ? AND id NOT IN "
                f"(SELECT id FROM {table} WHERE profile_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?)",
                (profile[0], profile[0], limit),
            )
            return fact

    def memories(self, name: str, *, utterances: bool = False) -> list[MemoryFact]:
        """Read only this person's facts or recent dated speech notes."""
        table = "person_utterances" if utterances else "person_facts"
        limit = 8 if utterances else 60
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT m.id, m.text, m.created_at FROM {table} m JOIN profiles p ON p.id = m.profile_id "
                "WHERE p.name = ? ORDER BY m.created_at DESC, m.rowid DESC LIMIT ?",
                (name, limit),
            ).fetchall()
        return [MemoryFact(str(row[0]), str(row[1]), int(row[2])) for row in rows]

    def forget_fact(self, name: str, query: str) -> ForgetMemoryResult:
        """Forget matching personal facts and remove corresponding speech notes."""
        if not query.strip():
            return ForgetMemoryResult(None, ())
        candidates = tuple(fact for fact in self.memories(name) if query.casefold() in fact.text.casefold())
        removed = candidates[0] if candidates else None
        with self._lock, self._connect() as connection:
            if removed is not None:
                connection.execute("DELETE FROM person_facts WHERE id = ?", (removed.id,))
            rows = connection.execute(
                "SELECT u.id, u.text, u.created_at FROM person_utterances u JOIN profiles p ON p.id=u.profile_id WHERE p.name=?",
                (name,),
            ).fetchall()
            for row in rows:
                if query.casefold() in str(row[1]).casefold():
                    connection.execute("DELETE FROM person_utterances WHERE id=?", (row[0],))
                    if removed is None:
                        removed = MemoryFact(str(row[0]), str(row[1]), int(row[2]))
        return ForgetMemoryResult(removed, candidates)

    def save_voice(self, name: str, embedding: np.ndarray) -> None:
        """Attach an attributed voice template to an existing face profile."""
        vector = _normalise_embedding(embedding)
        with self._lock, self._connect() as connection:
            row = connection.execute("SELECT voice_embedding FROM profiles WHERE name=?", (name,)).fetchone()
            if row is None:
                raise IdentityStoreError("A face profile is required before linking a voice.")
            previous = np.frombuffer(row[0], dtype=np.float32)
            if previous.size:
                if previous.shape != vector.shape or float(np.dot(previous, vector)) < 0.6:
                    raise IdentityStoreError(
                        "This voice differs from the saved speaker; the existing template was kept."
                    )
                vector = _normalise_embedding(previous + vector)
            connection.execute("UPDATE profiles SET voice_embedding=? WHERE name=?", (vector.tobytes(), name))

    def match_voice(self, embedding: np.ndarray) -> tuple[str | None, float | None]:
        """Match a voice embedding by cosine similarity against saved templates."""
        candidate = _normalise_embedding(embedding)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT name, voice_embedding FROM profiles WHERE length(voice_embedding) > 0"
            ).fetchall()

        best_name: str | None = None
        best_similarity: float | None = None
        second_similarity = -1.0
        for name, stored in rows:
            template = _normalise_embedding(np.frombuffer(stored, dtype=np.float32))
            if candidate.shape != template.shape:
                continue
            similarity = float(np.dot(candidate, template))
            if best_similarity is None or similarity > best_similarity:
                second_similarity = best_similarity if best_similarity is not None else -1.0
                best_name = str(name)
                best_similarity = similarity
            else:
                second_similarity = max(second_similarity, similarity)

        if (
            best_similarity is None
            or best_similarity < _VOICE_SIMILARITY_THRESHOLD
            or best_similarity - second_similarity < 0.08
        ):
            return None, best_similarity
        return best_name, best_similarity

    def embed_voice(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Extract a local ECAPA-TDNN speaker embedding from mono PCM audio."""
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            raise IdentityStoreError("No speech audio was captured.")
        if float(np.max(np.abs(samples))) > 1.5:
            samples = samples / 32768.0
        if sample_rate <= 0:
            raise IdentityStoreError("The microphone reported an invalid sample rate.")

        import torch
        import torchaudio.functional
        from speechbrain.inference.speaker import EncoderClassifier

        if sample_rate != _VOICE_SAMPLE_RATE:
            waveform = torchaudio.functional.resample(
                torch.from_numpy(samples),
                orig_freq=sample_rate,
                new_freq=_VOICE_SAMPLE_RATE,
            ).numpy()
        else:
            waveform = samples
        if waveform.size < int(_VOICE_SAMPLE_RATE * _MIN_VOICE_SECONDS):
            raise IdentityStoreError("Speak for at least two seconds so voice matching is more reliable.")

        with self._speaker_classifier_lock:
            if self._speaker_classifier is None:
                self._speaker_classifier = EncoderClassifier.from_hparams(
                    source=_SPEAKER_MODEL,
                    savedir=str(self.model_path),
                    run_opts={"device": "cpu"},
                )
            classifier = self._speaker_classifier
        with torch.inference_mode():
            result = classifier.encode_batch(torch.from_numpy(waveform).unsqueeze(0))
        return _normalise_embedding(result.squeeze().detach().cpu().numpy())

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path)
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()


def _ensure_face_schema(connection: sqlite3.Connection) -> None:
    """Add model and seen-time columns without removing existing rows."""
    profile_columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(profiles)")}
    if "first_seen" not in profile_columns:
        connection.execute("ALTER TABLE profiles ADD COLUMN first_seen INTEGER")
    if "last_seen" not in profile_columns:
        connection.execute("ALTER TABLE profiles ADD COLUMN last_seen INTEGER")
    vector_columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(face_vectors)")}
    if "model" not in vector_columns:
        connection.execute("ALTER TABLE face_vectors ADD COLUMN model TEXT NOT NULL DEFAULT 'sface-2021dec'")


def _normalise_embedding(embedding: np.ndarray) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if vector.size == 0 or not np.isfinite(norm) or norm == 0.0:
        raise IdentityStoreError("The speaker model returned an invalid voice embedding.")
    return vector / norm
