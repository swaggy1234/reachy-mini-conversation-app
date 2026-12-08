"""Persistent, bounded audio-to-camera yaw calibration for supervised observations."""

import json
import math
import sqlite3
from typing import Any
from pathlib import Path
from statistics import median


class AVLearning:
    """Store supervised DoA-to-face observations in SQLite and derive a bounded yaw offset."""

    def __init__(self, path: Path):
        """Open (creating if needed) the ``attempts`` table at ``path``."""
        self.path = path
        with self._connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, observation TEXT NOT NULL, "
                "confirmed INTEGER NOT NULL DEFAULT 0, active INTEGER NOT NULL DEFAULT 0)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=1)

    def record(self, observation: dict[str, Any]) -> None:
        """Append one observation as an unconfirmed, inactive attempt."""
        with self._connect() as db:
            db.execute("INSERT INTO attempts(observation) VALUES (?)", (json.dumps(observation, allow_nan=False),))

    def _model(self, db: sqlite3.Connection) -> dict[str, Any]:
        rows = db.execute("SELECT id, observation FROM attempts WHERE active = 1 ORDER BY id").fetchall()
        errors = []
        offset = 0.0
        for _, raw in rows:
            item = json.loads(raw)
            error = item["baseline_error_deg"]
            errors.append(error)
            if len(errors) >= 3:
                target = max(-12.0, min(12.0, median(errors[-15:])))
                offset += max(-2.0, min(2.0, 0.35 * (target - offset)))
        uncertainty = median(abs(v - median(errors[-15:])) for v in errors[-15:]) if len(errors) >= 3 else None
        return {
            "offset_deg": offset,
            "verified_count": len(errors),
            "uncertainty_mad_deg": uncertainty,
            "version": rows[-1][0] if rows else 0,
        }

    def read(self) -> dict[str, Any]:
        """Return the current offset model, the 24 latest attempts and their confirmed median error."""
        with self._connect() as db:
            model = self._model(db)
            rows = db.execute(
                "SELECT id, observation, confirmed, active FROM attempts ORDER BY id DESC LIMIT 24"
            ).fetchall()
        recent = [
            dict(json.loads(raw), id=key, confirmed=bool(confirmed), active=bool(active))
            for key, raw, confirmed, active in rows
        ]
        verified = [abs(item["angular_error_deg"]) for item in recent if item["confirmed"]]
        return {
            "model": model,
            "attempts": recent,
            "recent_confirmed_median_error_deg": median(verified) if verified else None,
        }

    def control(self, action: str, attempt_id: int | None = None) -> bool:
        """Apply ``reset``, ``rollback`` or ``confirm`` (of ``attempt_id``); return whether it took effect."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if action == "reset":
                db.execute("UPDATE attempts SET active=0 WHERE active=1")
                return True
            if action == "rollback":
                db.execute("UPDATE attempts SET active=0 WHERE id=(SELECT MAX(id) FROM attempts WHERE active=1)")
                return True
            if action != "confirm" or type(attempt_id) is not int:
                return False
            row = db.execute("SELECT observation, confirmed FROM attempts WHERE id=?", (attempt_id,)).fetchone()
            if row is None or row[1]:
                return False
            sample = json.loads(row[0])
            error = sample.get("baseline_error_deg")
            if (
                sample.get("outcome") != "face_candidate"
                or not isinstance(error, (int, float))
                or not math.isfinite(error)
                or abs(error) > 25
            ):
                return False
            db.execute("UPDATE attempts SET confirmed=1, active=1 WHERE id=?", (attempt_id,))
            model = self._model(db)
            sample["model_version_after"] = model["version"]
            sample["offset_after_deg"] = model["offset_deg"]
            db.execute(
                "UPDATE attempts SET observation=? WHERE id=?", (json.dumps(sample, allow_nan=False), attempt_id)
            )
            return True
