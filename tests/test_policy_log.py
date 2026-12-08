"""Behaviour-cloning log: one JSON line per frame, off unless asked (operator request 2026-12-07)."""

import json
import math

from reachy_mini_conversation_app import policy_log


def test_off_by_default(monkeypatch) -> None:
    monkeypatch.delenv("REACHY_MINI_POLICY_LOG", raising=False)
    assert policy_log.make() is None


def test_rows_are_written_as_clean_json_lines(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("REACHY_MINI_POLICY_LOG", "1")
    monkeypatch.setenv("REACHY_MINI_POLICY_LOG_DIR", str(tmp_path))
    log = policy_log.make()
    assert log is not None
    log.record({"faces": [{"id": 1, "cx": 0.512345678}], "head_yaw": math.nan, "behaviour": "individual_gaze"})
    log.record({"faces": [], "behaviour": "group_alternate", "target": 2})
    log.flush()
    rows = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert [r["behaviour"] for r in rows] == ["individual_gaze", "group_alternate"]
    assert rows[0]["head_yaw"] is None and rows[0]["faces"][0]["cx"] == 0.5123 and "t" in rows[0]


def test_bad_gaze_stamps_the_moment_with_note_and_context(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("REACHY_MINI_POLICY_LOG", "1")
    monkeypatch.setenv("REACHY_MINI_POLICY_LOG_DIR", str(tmp_path))
    log = policy_log.make()
    assert log is not None
    log.record({"faces": [], "behaviour": "group_alternate", "target": 2})
    result = policy_log.feedback("should have looked at me")
    assert result["ok"] and result["behaviour"] == "group_alternate"
    rows = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert rows[-1]["event"] == "bad_gaze" and rows[-1]["note"] == "should have looked at me"
    assert rows[-1]["context"]["target"] == 2
