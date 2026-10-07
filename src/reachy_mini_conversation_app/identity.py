"""Local face profiles, optional voice templates, and per-person conversation memory."""

import time
import uuid
import sqlite3
import threading
from typing import Any, Iterator
from pathlib import Path
from contextlib import contextmanager

import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app.memory import MemoryFact, ForgetMemoryResult, normalize_memory_text
from reachy_mini_conversation_app.face_embeddings import FaceEncoder


_SPEAKER_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
_FACE_SIMILARITY_THRESHOLD = 0.45
_FACE_MATCH_MARGIN = 0.08
_VOICE_SIMILARITY_THRESHOLD = 0.35
_VOICE_SAMPLE_RATE = 16_000
_MIN_VOICE_SECONDS = 2.0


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
            for table in ("person_facts", "person_utterances"):
                connection.execute(
                    f"CREATE TABLE IF NOT EXISTS {table} (id TEXT PRIMARY KEY, "
                    "profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE, "
                    "text TEXT NOT NULL, created_at INTEGER NOT NULL)"
                )
        self.database_path.chmod(0o600)

    def has_voice_profiles(self) -> bool:
        """Return whether local voice templates are available for matching."""
        with self._connect() as connection:
            row = connection.execute("SELECT 1 FROM profiles WHERE length(voice_embedding) > 0 LIMIT 1").fetchone()
        return row is not None

    def has_face_profiles(self) -> bool:
        """Return whether SFace templates have been enrolled."""
        with self._connect() as connection:
            return connection.execute("SELECT 1 FROM face_vectors LIMIT 1").fetchone() is not None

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
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT id, voice_embedding FROM profiles WHERE name = ?", (clean_name,)
            ).fetchone()
            if row is None:
                cursor = connection.execute(
                    "INSERT INTO profiles(name, voice_embedding) VALUES (?, ?)",
                    (clean_name, voice.tobytes() if voice is not None else b""),
                )
                if cursor.lastrowid is None:
                    raise IdentityStoreError("Could not create the profile")
                profile_id = cursor.lastrowid
            else:
                profile_id = int(row[0])
                samples = connection.execute(
                    "SELECT embedding FROM face_vectors WHERE profile_id = ?", (profile_id,)
                ).fetchall()
                if (
                    samples
                    and max(float(np.dot(face, np.frombuffer(sample[0], dtype=np.float32))) for sample in samples)
                    < _FACE_SIMILARITY_THRESHOLD
                ):
                    raise IdentityStoreError("That name already belongs to a different face; choose a distinct name.")
                if voice is not None:
                    previous = np.frombuffer(row[1], dtype=np.float32)
                    merged = _normalise_embedding(previous + voice) if previous.size == voice.size else voice
                    connection.execute(
                        "UPDATE profiles SET voice_embedding = ? WHERE id = ?", (merged.tobytes(), profile_id)
                    )
            connection.execute(
                "INSERT INTO face_vectors(profile_id, embedding) VALUES (?, ?)", (profile_id, face.tobytes())
            )
            connection.execute(
                "DELETE FROM face_vectors WHERE profile_id = ? AND id NOT IN "
                "(SELECT id FROM face_vectors WHERE profile_id = ? ORDER BY id DESC LIMIT 5)",
                (profile_id, profile_id),
            )

    def forget(self, name: str) -> bool:
        """Delete the face, optional voice, notes, and facts for one person."""
        with self._lock, self._connect() as connection:
            return connection.execute("DELETE FROM profiles WHERE name = ?", (name.strip(),)).rowcount > 0

    def recognize_face(self, face_crop: NDArray[np.uint8]) -> str | None:
        """Match one face, rejecting weak or ambiguous similarity scores."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT profiles.name, face_vectors.embedding FROM profiles "
                "JOIN face_vectors ON profiles.id = face_vectors.profile_id"
            ).fetchall()
        if not rows:
            return None
        candidate = self.embed_face(face_crop)
        scores: dict[str, float] = {}
        for name, stored in rows:
            vector = np.frombuffer(stored, dtype=np.float32)
            if vector.shape == candidate.shape:
                scores[str(name)] = max(scores.get(str(name), -1.0), float(np.dot(candidate, vector)))
        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        if not ranked or ranked[0][1] < _FACE_SIMILARITY_THRESHOLD:
            return None
        if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < _FACE_MATCH_MARGIN:
            return None
        return ranked[0][0]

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


def _normalise_embedding(embedding: np.ndarray) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if vector.size == 0 or not np.isfinite(norm) or norm == 0.0:
        raise IdentityStoreError("The speaker model returned an invalid voice embedding.")
    return vector / norm
