"""Co-host mode: presenting to a remembered audience that may be out of the camera view."""

import math

import pytest

from reachy_mini_conversation_app.attention.presenter import PresenterSweep


def test_presents_to_remembered_audience_out_of_view_and_returns_to_the_co_host():
    """Presenting sweeps the remembered audience out of view and returns to the co-host."""
    sweep = PresenterSweep()
    # Before the wake: Reachy faced the audience (two people near 0°, one at -20°).
    sweep.observe({7: math.radians(2), 8: math.radians(-3), 9: math.radians(-22)}, now=0.0)
    # It turned 60° left to the co-host; only the co-host is in view now.
    for t in range(10, 30):
        sweep.observe({1: math.radians(60)}, now=float(t))
    looks = []
    t = 30.0
    while t < 40.0:  # The co-host asked it to tell them about the lab: 10 s of speaking to the group.
        looks.append(sweep.target(t, presenting=True, partner=1))
        t += 0.25
    audience = [look for look in looks if look[0] < 0]
    partner = [look for look in looks if look[0] == 1]
    assert audience and partner
    bearings = sorted({round(math.degrees(b)) for _id, b in audience})
    assert bearings == [-22, -1]  # Two clusters: the pair near 0° looked at together, and the one at -22°.
    assert all(b == pytest.approx(math.radians(60)) for _id, b in partner)
    # The presentation ends: it looks back at the co-host, then leaves the gaze to face tracking.
    assert sweep.target(41.0, presenting=False, partner=1) is not None  # A pause between sentences keeps presenting.
    assert sweep.target(43.5, presenting=False, partner=None) == (1, pytest.approx(math.radians(60)))
    assert sweep.target(50.0, presenting=False, partner=None) is None


def test_no_audience_or_stale_memory_leaves_the_gaze_alone():
    """With no audience or only stale memory, the presenter leaves the gaze alone."""
    sweep = PresenterSweep()
    sweep.observe({1: 0.5}, now=0.0)  # Only the co-host was ever seen.
    assert sweep.target(1.0, presenting=True, partner=1) is None
    old = PresenterSweep()
    old.observe({7: 0.0}, now=0.0)
    old.observe({1: 1.0}, now=200.0)  # The audience was seen over two minutes ago.
    assert old.target(200.5, presenting=True, partner=1) is None
