"""Behaviour-cloning log: one JSON line per frame, off unless asked (operator request 2026-12-07)."""

import json
import math

from reachy_mini_conversation_app import policy_log


def test_off_by_default(monkeypatch) -> None:
    """The policy log is off by default."""
    monkeypatch.delenv("REACHY_MINI_POLICY_LOG", raising=False)
    assert policy_log.make() is None


def test_rows_are_written_as_clean_json_lines(tmp_path, monkeypatch) -> None:
    """Rows are written as clean JSON lines with rounded floats and NaN as null."""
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
    """Bad-gaze feedback stamps the moment with the note and the latest context."""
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


def test_bad_gaze_records_the_desired_alternative(tmp_path, monkeypatch) -> None:
    """Bad-gaze feedback records a known desired alternative and drops unknown ones."""
    monkeypatch.setenv("REACHY_MINI_POLICY_LOG", "1")
    monkeypatch.setenv("REACHY_MINI_POLICY_LOG_DIR", str(tmp_path))
    log = policy_log.make()
    assert log is not None
    log.record({"faces": [], "behaviour": "group_crowd_pan", "target": -1})
    policy_log.feedback("", desired="glance_cohost")
    policy_log.feedback("", desired="fly_away")
    rows = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert rows[-2]["desired"] == "glance_cohost" and rows[-1]["desired"] is None


def test_policy_context_separates_observations_from_teacher_labels() -> None:
    """The policy context keeps observations separate from teacher labels."""
    from types import SimpleNamespace

    from reachy_mini_conversation_app.people import PeopleGaze
    from reachy_mini_conversation_app.attention import policy_mode
    from reachy_mini_conversation_app.attention.presenter import PresenterSweep

    host = SimpleNamespace(
        snapshot=lambda: {
            "state": "answering",
            "cohost_request": True,
            "audience": "group",
            "addressee": None,
            "intent": "tour",
            "playback": None,
        }
    )
    fake = SimpleNamespace(
        parcs_host=host,
        _presenter=PresenterSweep(),
        _policy_prev={},
        _policy_mode=policy_mode.resolve("hybrid"),
        _responding=False,
        _voice_attention=SimpleNamespace(state=SimpleNamespace(speech_start_mono=9.0, speech_end_mono=None)),
        _group_framing=SimpleNamespace(people=lambda now: 3),
    )
    decision = SimpleNamespace(speech_aim_track_id=4, primary=4, interaction_state="listening")
    ctx = SimpleNamespace(group_addressed=True, addressee_id=None, allow_glance=True, topic_boundary=False)
    pose = [[math.cos(0.3), -math.sin(0.3), 0, 0], [math.sin(0.3), math.cos(0.3), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    first = PeopleGaze._policy_context(
        fake,
        10.0,
        [{"id": 4}],
        pose,
        ctx,
        decision,
        {"reason": "presenting_to_audience", "target": -1},
        "social",
        True,
    )
    second = PeopleGaze._policy_context(
        fake,
        11.5,
        [{"id": 4}],
        pose,
        ctx,
        decision,
        {"reason": "presenting_to_audience", "target": -1},
        "social",
        True,
    )
    obs, teacher = second["obs"], second["teacher"]
    assert first["obs"]["prev_behaviour"] is None and obs["prev_behaviour"] == "presenting_to_audience"
    assert obs["interaction_mode"] == "co-hosting" and obs["floor"] == "human" and obs["turn_s"] == 2.5
    assert math.isclose(obs["capture_head_yaw"], 0.3) and obs["policy_mode"] == "rule"
    assert teacher["behaviour"] == "presenting_to_audience" and teacher["dwell_s"] == 1.5
    assert "behaviour" not in obs and "target" not in obs  # Teacher outputs never leak into the inputs.
