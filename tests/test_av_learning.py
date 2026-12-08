from reachy_mini_conversation_app.attention.av_learning import AVLearning


def test_verified_offsets_converge_on_controlled_holdout_and_survive_restart(tmp_path):
    """Verified offsets converge on a controlled holdout and persist across a restart."""
    db = tmp_path / "calibration.sqlite3"
    learning = AVLearning(db)
    learning.record({"outcome": "camera_stall_or_reconnect"})
    assert not learning.control("confirm", 1)
    for error in (7, 8, 9, 8, 8, 24, 8, 7, 9):
        learning.record({"outcome": "face_candidate", "baseline_error_deg": error, "angular_error_deg": error})
        attempt = learning.read()["attempts"][0]
        assert learning.control("confirm", attempt["id"])
        assert not learning.control("confirm", attempt["id"])
    model = AVLearning(db).read()["model"]
    assert model["verified_count"] == 9
    assert 0 < model["offset_deg"] <= 12
    held_out = [7, 9, 8]
    assert sum(abs(error - model["offset_deg"]) for error in held_out) < sum(map(abs, held_out))
    assert learning.control("rollback")
    assert learning.read()["model"]["verified_count"] == 8
    assert learning.control("reset")
    assert learning.read()["model"]["offset_deg"] == 0
    assert len(learning.read()["attempts"]) == 10
    assert not learning.control("confirm", attempt["id"])
