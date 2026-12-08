#!/usr/bin/env python3
"""Policy tests for silent-listener / multi-face DoA abuse."""

from __future__ import annotations
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from attribution import AttrState, SpeakerAttributionManager  # noqa: E402


def main() -> int:
    """Check that DoA alone never selects a silent face and that LR-ASD decides single and multiple speakers."""
    m = SpeakerAttributionManager()
    two = [
        {"id": 1, "name": "Speaker", "box": [200, 100, 120, 160]},
        {"id": 2, "name": "Silent", "box": [700, 100, 120, 160]},
    ]
    # A: speech + two faces + no neural → must NOT select Silent via DoA
    r = m.attribute(
        tracks=two,
        width=1280,
        height=720,
        doa_angle=2.4,  # nearer face 2
        speech_detected=True,
        lrasd_scores=None,
        asd_backend="test",
        neural_ready=False,
        neural_block_reason="no_pcm",
    )
    assert r.state == AttrState.UNKNOWN_SPEAKER and r.active_ids == [], r

    # B: neural says face 1 speaking
    r2 = m.attribute(
        tracks=two,
        width=1280,
        height=720,
        doa_angle=2.4,
        speech_detected=True,
        lrasd_scores={1: 0.92, 2: 0.18},
        asd_backend="lrasd",
        neural_ready=True,
    )
    assert r2.state == AttrState.VISIBLE_SPEAKER and r2.active_ids == [1], r2

    # C: both high → multiple
    r3 = m.attribute(
        tracks=two,
        width=1280,
        height=720,
        doa_angle=1.5,
        speech_detected=True,
        lrasd_scores={1: 0.88, 2: 0.84},
        asd_backend="lrasd",
        neural_ready=True,
    )
    assert r3.state == AttrState.MULTIPLE_SPEAKERS, r3

    print("attribution policy OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
