"""Group framing: centre a group that fits in view, alternate when it is too wide (operator request 2026-12-06)."""

import math

from reachy_mini_conversation_app.attention.group_framing import GroupFraming


def test_two_faces_in_view_are_centred_between_them() -> None:
    framing = GroupFraming()
    aim = framing.plan({1: (1, 200.0, 220.0), 2: (2, 440.0, 260.0)}, 640, 10.0)
    assert aim is not None and aim.kind == "center_pixels"
    assert aim.pixel == (320.0, 240.0)


def test_single_face_leaves_individual_tracking() -> None:
    framing = GroupFraming()
    framing.observe({1: 0.1}, 10.0)
    assert framing.plan({1: (1, 300.0, 240.0)}, 640, 10.0) is None


def test_group_that_fits_but_is_partly_out_of_view_is_centred_by_bearing() -> None:
    framing = GroupFraming()
    framing.observe({1: math.radians(-15), 2: math.radians(15)}, 10.0)
    aim = framing.plan({1: (1, 600.0, 240.0)}, 640, 10.5)
    assert aim is not None and aim.kind == "center_world"
    assert abs(aim.world_yaw) < 1e-9


def test_wide_group_glides_slowly_back_and_forth() -> None:
    framing = GroupFraming(dwell_s=3.0, glide_rad_s=math.radians(10))
    framing.observe({1: math.radians(-50), 2: math.radians(50)}, 10.0)
    face = {1: (1, 320.0, 240.0)}
    yaws = []
    t = 10.0
    while t <= 30.0:
        aim = framing.plan(face, 640, t)
        assert aim is not None and aim.kind == "alternate" and aim.world_yaw is not None
        yaws.append((t, aim.target, aim.world_yaw))
        framing.observe({1: math.radians(-50), 2: math.radians(50)}, t)
        t += 0.1
    steps = [abs(b[2] - a[2]) for a, b in zip(yaws, yaws[1:])]
    assert max(steps) <= math.radians(10) * 0.1 + 1e-9  # Never faster than the glide rate.
    assert yaws[0][2] == math.radians(-50)  # Starts on the most recently seen person.
    at_13 = next(y for y in yaws if y[0] >= 13.25)
    assert at_13[1] == 2  # After dwelling 3 s it heads to the other person...
    arrive = next(y for y in yaws if y[1] == 2 and abs(y[2] - math.radians(50)) < 1e-6)
    assert arrive[0] >= 13.0 + 9.9  # ...taking ~10 s to cross 100° at 10°/s.
    assert any(y[1] == 1 and y[0] > arrive[0] + 3.0 for y in yaws)  # Then back again.


def test_wide_group_turns_to_a_voice_heard_outside_the_view() -> None:
    framing = GroupFraming()
    framing.observe({1: math.radians(-50), 2: math.radians(50)}, 10.0)
    aim = framing.plan({1: (1, 320.0, 240.0)}, 640, 10.0, speech_yaw=math.radians(45))
    assert aim is not None and aim.kind == "speaker" and aim.target == 2


def test_wide_group_holds_an_attributed_speaker() -> None:
    framing = GroupFraming()
    framing.observe({1: math.radians(-50), 2: math.radians(50)}, 10.0)
    aim = framing.plan({2: (2, 320.0, 240.0)}, 640, 10.0, speaker=2)
    assert aim is not None and aim.kind == "speaker" and aim.target == 2


def test_departed_person_leaves_the_group() -> None:
    framing = GroupFraming(memory_s=10.0)
    framing.observe({1: 0.0, 2: math.radians(60)}, 10.0)
    framing.observe({1: 0.0}, 21.0)
    assert framing.plan({1: (1, 320.0, 240.0)}, 640, 21.0) is None


def test_survey_pans_near_extreme_then_far_extreme_slowly() -> None:
    from reachy_mini_conversation_app.attention.group_framing import SurveySweep

    sweep = SurveySweep(reach_rad=math.radians(148), rate_rad_s=math.radians(15))
    sweep.start(math.radians(20), 0.0)
    yaws = []
    t = 0.0
    while (yaw := sweep.step(t)) is not None:
        yaws.append(yaw)
        t += 0.1
        assert t < 60
    assert max(yaws) == math.radians(148) and min(yaws) == math.radians(-148)
    assert yaws.index(max(yaws)) < yaws.index(min(yaws))  # Near side (left, +) first.
    assert max(abs(b - a) for a, b in zip(yaws, yaws[1:])) <= math.radians(15) * 0.1 + 1e-9
    assert not sweep.active
    assert 26 < t < 30  # 128° + 296° at 15°/s.


def test_people_found_by_a_survey_are_remembered_after_it() -> None:
    framing = GroupFraming(memory_s=10.0, survey_memory_s=90.0)
    framing.observe({1: math.radians(-120)}, 0.0, surveying=True)
    framing.observe({2: math.radians(120)}, 20.0, surveying=True)
    framing.observe({2: math.radians(120)}, 30.0)
    assert framing.people(60.0) == 2
    aim = framing.plan({2: (2, 320.0, 240.0)}, 640, 60.0)
    assert aim is not None and aim.kind == "alternate"


def test_gaze_holds_the_last_speaker_through_the_reply_then_returns_to_the_group() -> None:
    framing = GroupFraming(hold_s=5.0)
    framing.observe({1: math.radians(-50), 2: math.radians(50)}, 10.0)
    face = {1: (1, 320.0, 240.0)}
    talking = framing.plan(face, 640, 10.0, speech_yaw=math.radians(48))
    assert talking is not None and talking.kind == "speaker" and talking.target == 2
    pause = framing.plan(face, 640, 13.0)  # They paused: still on them.
    assert pause is not None and pause.kind == "speaker" and pause.target == 2
    replying = framing.plan(face, 640, 20.0, responding=True)  # Robot answers them past the hold.
    assert replying is None or replying.target == 2
    framing._hold = (2, math.radians(50), 14.0)
    reply = framing.plan(face, 640, 13.9, responding=True)
    assert reply is not None and reply.target == 2
    after = framing.plan(face, 640, 13.9 + 5.1)
    assert after is not None and after.kind == "alternate"


def test_speaker_in_a_group_that_fits_gets_the_gaze() -> None:
    framing = GroupFraming()
    framing.observe({1: math.radians(-10), 2: math.radians(10)}, 10.0)
    faces = {1: (1, 250.0, 240.0), 2: (2, 390.0, 240.0)}
    aim = framing.plan(faces, 640, 10.0, speaker=2)
    assert aim is not None and aim.kind == "speaker" and aim.target == 2
    assert framing.plan(faces, 640, 16.0).kind == "center_pixels"  # After the hold: back to the centre.
