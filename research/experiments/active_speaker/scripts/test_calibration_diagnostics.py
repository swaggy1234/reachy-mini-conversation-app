"""Hardware-free checks for frozen calibration and read-only speaker diagnostics."""

import sys
import math
import unittest
from types import SimpleNamespace
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attribution import SpeakerAttributionManager
from calibration import Calibration, fit_calibration
from diagnostics import pose_diagnostics, shadow_attribution


REFS = {"left": 45, "front": 90, "right": 135}


def capture(offset, start):
    """Build a synthetic left/front/right capture with DoA shifted by ``offset`` and timestamps from ``start``."""
    return {
        key: {
            "samples": [
                {
                    "received_mono": start + i * 10 + k * 0.1,
                    "angle_deg": value + offset,
                    "speech_detected": True,
                    "context": {"monotonic": start + i * 10 + k * 0.1, "head_yaw": 0.2, "body_yaw": 0.1},
                }
                for k in range(8)
            ]
        }
        for i, (key, value) in enumerate(REFS.items())
    }


class DiagnosticsTests(unittest.TestCase):
    """Hardware-free tests for calibration fitting, pose diagnostics and shadow attribution."""

    def test_held_out_fit_and_reused_capture(self):
        """Fit on one capture, validate on another, and reject reused or disagreeing captures."""
        train = capture(-10, 100)
        report = fit_calibration(train, capture(-9, 200), REFS)
        self.assertTrue(report["validated"])
        self.assertAlmostEqual(report["offset_rad"], math.radians(-10))
        self.assertAlmostEqual(report["held_out"]["left"]["calibrated_error_deg"], 1)
        with self.assertRaisesRegex(ValueError, "independent"):
            fit_calibration(train, train, REFS)
        self.assertFalse(fit_calibration(train, capture(12, 200), REFS)["validated"])

    def test_moving_head_cannot_fit(self):
        """Reject training captures where the head yaw moves."""
        training = capture(-10, 100)
        training["right"]["samples"][1]["context"]["head_yaw"] = 0.4
        with self.assertRaisesRegex(ValueError, "yaw changed"):
            fit_calibration(training, capture(-10, 200), REFS)

    def test_lone_face_does_not_train_calibration_or_become_speaker(self):
        """Keep the locked offset and select no speaker for a lone face without neural evidence."""
        calibration = Calibration(-0.15, "fixture", True)
        manager = SpeakerAttributionManager(calibration=calibration)
        for angle in (0.8, 1.6, 2.7):
            result = manager.attribute(
                tracks=[{"id": 1, "box": [580, 20, 100, 120]}],
                width=1280,
                height=720,
                doa_angle=angle,
                speech_detected=True,
                lrasd_scores=None,
                asd_backend="bridge",
                neural_ready=False,
            )
            self.assertEqual(result.doa_offset_rad, -0.15)
            self.assertAlmostEqual(result.doa_angle_rad, angle)
            self.assertEqual(result.active_ids, [])

    def test_heading_and_staleness(self):
        """Report head and voice headings and drop the voice bearing when pose and DoA are stale."""
        head = math.radians(35)
        m = np.eye(4)
        m[:2, :2] = [[math.cos(head), -math.sin(head)], [math.sin(head), math.cos(head)]]
        sample = {"matrix": m, "body": math.radians(20), "received_mono": 10.1}
        result = pose_diagnostics(sample, math.radians(60), 10)
        self.assertAlmostEqual(result["head_reference_deg"], 35)
        self.assertAlmostEqual(result["head_relative_to_body_deg"], 15)
        self.assertAlmostEqual(result["voice_reference_deg"], 65)
        self.assertIsNone(result["room_heading_deg"])
        self.assertNotIn("voice_reference_deg", pose_diagnostics(sample, math.pi / 2, 9.5))

    def test_shadow_proposal_requires_existing_interval_and_calibrated_geometry(self):
        """Propose a shadow candidate only for a fresh, calibrated, unambiguous closed interval."""
        interval = {
            "reason": "speech_flag_supported_shadow",
            "candidate_track_id": 3,
            "angle_rad": 1.4,
            "interval": [9.0, 9.8],
            "speech_flag_count": 3,
        }
        overlay = {"asd": {"doa": {"interval_shadow": interval}}, "multiparty": {"face_timestamp_mono": 9.85}}
        calibration = Calibration(-0.1, "fixture", True)
        tracks = [SimpleNamespace(track_id=3, face_bearing_rad=1.5), SimpleNamespace(track_id=4, face_bearing_rad=2)]
        proposal = shadow_attribution(overlay, tracks, calibration, 10)
        self.assertEqual(proposal["candidate_track_id"], 3)
        self.assertFalse(proposal["motor_eligible"])
        self.assertEqual(
            shadow_attribution(overlay, tracks, calibration, 10, same_clock=False)["reason"],
            "unverified_camera_clock",
        )
        self.assertEqual(shadow_attribution(overlay, tracks, calibration, 11)["status"], "UNKNOWN")
        tracks[1].face_bearing_rad = 1.51
        self.assertEqual(shadow_attribution(overlay, tracks, calibration, 10)["reason"], "ambiguous_calibrated_match")
        overlay["asd"]["assistant_speaking"] = True
        self.assertEqual(shadow_attribution(overlay, tracks, calibration, 10)["reason"], "playback_or_overlap")


if __name__ == "__main__":
    unittest.main()
