"""Group gaze: take turns looking at each person, slowly, across and back (operator requests 2026-12-06/07)."""

import math

from reachy_mini_conversation_app.attention.group_framing import GroupFraming


def test_three_people_in_view_take_turns_1_2_3_then_back() -> None:
    """Three people in view take turns in order 1, 2, 3 and then back."""
    # Operator request 2026-12-07: even when everyone fits on screen, look at each person in turn.
    framing = GroupFraming(dwell_s=2.0, glide_rad_s=math.radians(10))
    where = {1: math.radians(-20), 2: math.radians(0), 3: math.radians(20)}
    pixels = {1: (1, 340.0, 360.0), 2: (2, 640.0, 360.0), 3: (3, 940.0, 360.0)}
    framing.observe({1: where[1]}, 0.0)  # Person 1 seen last, so the turn starts with them.
    t, order = 0.05, []
    while t < 40.0:
        framing.observe(where, t)
        aim = framing.plan(pixels, 1280, t)
        assert aim is not None and aim.kind == "alternate"
        if not order or order[-1] != aim.target:
            order.append(aim.target)
        t += 0.05
    assert order[:7] == [1, 2, 3, 2, 1, 2, 3]


def test_crowd_is_panned_end_to_end_without_stopping_on_each_face() -> None:
    """A crowd is panned end to end without stopping on each face."""
    framing = GroupFraming(glide_rad_s=math.radians(10), crowd_dwell_s=1.0)
    crowd = {i: math.radians(-30 + 15 * i) for i in range(5)}  # Five people from -30° to +30°.
    framing.observe({0: crowd[0]}, 0.0)
    framing.observe(crowd, 0.05)
    t, yaws, kinds = 0.1, [], set()
    while t < 30.0:
        framing.observe(crowd, t)
        aim = framing.plan({}, 1280, t)
        assert aim is not None and aim.world_yaw is not None
        kinds.add(aim.kind)
        yaws.append((t, aim.world_yaw))
        t += 0.1
    assert kinds == {"crowd"}
    assert max(abs(b[1] - a[1]) for a, b in zip(yaws, yaws[1:])) <= math.radians(10) * 0.1 + 1e-9
    # Pauses only at the ends: never sits still near the middle people.
    still = [y for (_, y), (_, z) in zip(yaws, yaws[1:]) if abs(z - y) < 1e-9]
    assert still and all(abs(abs(y) - math.radians(30)) < math.radians(1) for y in still)
    assert min(y for _, y in yaws) <= math.radians(-29) and max(y for _, y in yaws) >= math.radians(29)


def test_packed_crowd_still_counts_as_a_crowd() -> None:
    """Closely packed people still count as a crowd."""
    framing = GroupFraming()
    framing.observe({i: math.radians(-15 + 5 * i) for i in range(7)}, 0.0)  # Seven people 5° apart.
    assert framing.people(0.0) >= framing.crowd_min


def test_one_empty_look_does_not_forget_a_person() -> None:
    """A single empty look does not make the framing forget a person."""
    # Live 10:21: a single miss (head lag, edge of reach) dropped the others and the back-and-forth stopped.
    framing = GroupFraming(dwell_s=1.0, glide_rad_s=math.radians(20))
    framing.observe({1: math.radians(-30), 2: math.radians(30)}, 0.0)
    t, visits = 0.1, []
    while t < 30.0:
        aim = framing.plan({}, 1280, t)  # Nobody is ever seen again after t=0.
        if aim is None:
            break
        if not visits or visits[-1] != aim.target:
            visits.append(aim.target)
        t += 0.1
    assert visits[:3] == [1, 2, 1]  # Each spot was found empty once and still visited again.


def test_resting_on_a_person_in_view_tracks_their_face() -> None:
    """Resting on a person in view tracks their face rather than a bearing."""
    framing = GroupFraming(dwell_s=3.0)
    framing.observe({1: math.radians(-20), 2: math.radians(20)}, 0.0)
    framing.observe({1: math.radians(-20)}, 0.1)
    aim = framing.plan({1: (1, 640.0, 360.0)}, 1280, 0.2)
    aim = framing.plan({1: (1, 640.0, 360.0)}, 1280, 0.3)
    assert aim is not None and aim.target == 1 and aim.world_yaw is None  # The face itself, not a bearing.


def test_resting_centres_the_face_in_view_even_under_a_new_track_id() -> None:
    """Resting centres the face in view even when it has a new track id."""
    framing = GroupFraming(dwell_s=3.0)
    framing.observe({1: math.radians(-20), 2: math.radians(20)}, 0.0)
    framing.observe({1: math.radians(-20)}, 0.1)
    framing.plan({}, 1280, 0.2)
    # Re-identified as track 7, no bearing yet: centre that face rather than the remembered angle.
    aim = framing.plan({7: (7, 900.0, 360.0)}, 1280, 0.3)
    assert aim is not None and aim.target == 7 and aim.world_yaw is None


def test_locks_onto_the_next_persons_face_as_soon_as_it_is_in_view() -> None:
    """The glide locks onto the next person's face as soon as it is in view."""
    # Live 2026-12-07 14:44:03: it kept gliding level to a remembered angle with the person already in view.
    framing = GroupFraming(dwell_s=3.0)
    framing.observe({1: math.radians(-20), 2: math.radians(20)}, 0.0)
    aim = framing.plan({}, 1280, 0.1, gaze_yaw=0.0)
    assert aim is not None and aim.world_yaw is not None  # Gliding from straight ahead, nobody in view yet.
    framing.observe({1: math.radians(-20)}, 0.3)
    aim = framing.plan({1: (1, 200.0, 300.0)}, 1280, 0.3, gaze_yaw=math.radians(-5))
    assert aim is not None and aim.target == 1 and aim.world_yaw is None  # Their face, mid-glide.


def test_single_face_leaves_individual_tracking() -> None:
    """A single face is left to individual tracking."""
    framing = GroupFraming()
    framing.observe({1: 0.1}, 10.0)
    assert framing.plan({1: (1, 300.0, 240.0)}, 640, 10.0) is None


def test_wide_group_glides_slowly_back_and_forth() -> None:
    """A wide group is glided slowly back and forth."""
    framing = GroupFraming(dwell_s=3.0, glide_rad_s=math.radians(10))
    framing.observe({1: math.radians(-50), 2: math.radians(50)}, 10.0)
    yaws = []
    t = 10.0
    while t <= 30.0:
        aim = framing.plan({}, 640, t)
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


def test_turn_taking_keeps_going_when_everyone_is_briefly_in_view_mid_glide() -> None:
    """Turn-taking continues when everyone is briefly in view mid-glide."""
    # Live 2026-12-07: passing the middle, all three faces showed at once and the sweep restarted.
    framing = GroupFraming(dwell_s=1.0)
    wide = {1: math.radians(-40), 2: math.radians(0), 3: math.radians(40)}
    framing.observe(wide, 10.0)
    assert framing.plan({1: (1, 640.0, 360.0)}, 1280, 10.0).kind == "alternate"
    everyone = {1: (1, 300.0, 360.0), 2: (2, 640.0, 360.0), 3: (3, 980.0, 360.0)}
    for step in range(30):
        t = 10.1 + step * 0.1
        framing.observe(wide, t)
        aim = framing.plan(everyone, 1280, t)
        assert aim is not None and aim.kind == "alternate"


def test_slow_sweep_remembers_the_far_person_and_forgets_an_empty_spot() -> None:
    """A slow sweep remembers the far person and forgets an empty spot."""
    framing = GroupFraming()  # Defaults: very slow glide, long memory.
    framing.observe({1: math.radians(-45), 2: math.radians(45)}, 0.0)
    t, visits = 0.0, []
    while t < 200.0:
        aim = framing.plan({}, 1280, t)
        if aim is None:
            break
        if not visits or visits[-1] != aim.target:
            visits.append(aim.target)
        here = abs(math.remainder(aim.world_yaw - math.radians(-45), math.tau)) < math.radians(20)
        if here and t < 100.0:  # Person 1 stays the whole time; person 2 is never seen again after t=0.
            framing.observe({1: math.radians(-45)}, t)
        t += 0.1
    assert 2 in visits  # Still remembered after the long, slow trip across...
    assert aim is None  # ...then dropped once their spot was seen empty, leaving one person.


def test_departed_person_leaves_the_group() -> None:
    """A person who has left drops out of the group."""
    framing = GroupFraming(memory_s=10.0)
    framing.observe({1: 0.0, 2: math.radians(60)}, 10.0)
    framing.observe({1: 0.0}, 21.0)
    assert framing.plan({1: (1, 320.0, 240.0)}, 640, 21.0) is None


def test_survey_pans_near_extreme_then_far_extreme_slowly() -> None:
    """The survey pans slowly to the near extreme and then the far extreme."""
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
    """People found during a survey are remembered afterwards."""
    framing = GroupFraming(memory_s=10.0, survey_memory_s=90.0)
    framing.observe({1: math.radians(-120)}, 0.0, surveying=True)
    framing.observe({2: math.radians(120)}, 20.0, surveying=True)
    framing.observe({2: math.radians(120)}, 30.0)
    assert framing.people(60.0) == 2
    aim = framing.plan({2: (2, 320.0, 240.0)}, 640, 60.0)
    assert aim is not None and aim.kind == "alternate"


# Talker attention (operator decisions 2026-12-07): no wake word needed; longest talker wins; back after 2.5 s.


def _talk(framing, faces, start, stop, yaw, step=0.1, **kw):
    """Speak from ``yaw`` between ``start`` and ``stop``; return the aims."""
    aims, t = [], start
    while t < stop:
        aims.append((t, framing.plan(faces, 1280, t, speech_yaw=yaw, **kw)))
        t = round(t + step, 6)
    return aims


def _wide_pair():
    framing = GroupFraming()
    framing.observe({1: math.radians(-50), 2: math.radians(50)}, 0.0)
    return framing


def test_a_remembered_person_talking_for_a_second_gets_the_gaze() -> None:
    """A remembered person talking for about a second gets the gaze."""
    framing = _wide_pair()
    aims = _talk(framing, {}, 0.1, 1.5, math.radians(48))
    assert all(a.kind != "speaker" for t, a in aims if t < 1.0)  # A word or a cough does not turn it.
    assert aims[-1][1].kind == "speaker" and aims[-1][1].target == 2


def test_the_talker_is_held_through_pauses_and_released_after_2_5_s_of_quiet() -> None:
    """The talker is held through pauses and released after 2.5 s of quiet."""
    framing = _wide_pair()
    _talk(framing, {}, 0.1, 2.0, math.radians(48))
    assert framing.plan({}, 1280, 3.5).kind == "speaker"  # 1.5 s pause between sentences: still on them.
    _talk(framing, {}, 3.6, 4.0, math.radians(48))
    assert framing.plan({}, 1280, 6.3).kind == "speaker"
    assert framing.plan({}, 1280, 6.6).kind != "speaker"  # 2.6 s of quiet: back to the group.


def test_the_robot_answering_keeps_the_gaze_on_the_talker() -> None:
    """The gaze stays on the talker while the robot answers."""
    framing = _wide_pair()
    _talk(framing, {}, 0.1, 2.0, math.radians(48))
    for t in (3.0, 5.0, 7.0):
        assert framing.plan({}, 1280, t, responding=True).kind == "speaker"
    assert framing.plan({}, 1280, 10.0).kind != "speaker"


def test_whoever_talks_longest_wins() -> None:
    """Whoever talks longest wins the gaze."""
    framing = _wide_pair()
    _talk(framing, {}, 0.1, 5.0, math.radians(-48))  # Person 1 has been talking for ~5 s.
    aims = _talk(framing, {}, 5.0, 7.0, math.radians(48))  # Person 2 interrupts for 2 s, person 1 quiet.
    # Person 1 is still "talking" for talk_gap_s, then person 2's longer run takes over.
    assert aims[-1][1].kind == "speaker" and aims[-1][1].target == 2
    framing2 = _wide_pair()
    t = 0.1
    while t < 8.0:  # Both talk over each other; person 1 started first and keeps talking.
        framing2.plan({}, 1280, t, speech_yaw=math.radians(-48 if int(t * 10) % 3 else 48))
        t = round(t + 0.1, 6)
    assert framing2.plan({}, 1280, 8.0, speech_yaw=math.radians(-48)).target == 1


def test_an_unseen_voice_is_turned_to_and_its_face_remembered() -> None:
    """An unseen voice is turned to and its face remembered once seen."""
    framing = _wide_pair()
    aims = _talk(framing, {}, 0.1, 1.2, math.radians(-110))
    assert all(a.kind != "voice_seek" for _, a in aims)  # Unseen direction needs 1.5 s.
    aims = _talk(framing, {}, 1.2, 3.0, math.radians(-110))
    seek = [a for _, a in aims if a.kind == "voice_seek"]
    assert seek and all(
        abs(b.world_yaw - a.world_yaw) <= math.radians(22) * 0.1 + 1e-9 for a, b in zip(seek, seek[1:])
    )
    framing.observe({7: math.radians(-105)}, 3.0)  # Their face comes into view.
    aim = framing.plan({7: (7, 640.0, 360.0)}, 1280, 3.1, speech_yaw=math.radians(-110))
    assert aim.kind == "speaker" and aim.target == 7
    assert framing.people(3.1) == 3


def test_an_unseen_voice_with_no_face_tries_the_mirror_then_is_ignored() -> None:
    """An unseen voice with no face is checked at the mirror bearing and then ignored."""
    framing = _wide_pair()
    t = 0.1
    kinds = []
    while t < 25.0:  # Within the 20 s ignore window after giving up.
        aim = framing.plan({}, 1280, t, speech_yaw=math.radians(-110), body_yaw=0.0)
        kinds.append((t, aim.kind if aim else None, aim.world_yaw if aim else None))
        t = round(t + 0.1, 6)
    seeks = [y for _, k, y in kinds if k == "voice_seek"]
    assert any(abs(math.degrees(y) + 110) < 1 for y in seeks)  # Looked where it was heard...
    assert any(abs(math.degrees(y) + 70) < 1 for y in seeks)  # ...then at the front/back mirror.
    assert kinds[-1][1] != "voice_seek"  # Then ignored that direction instead of staring.
