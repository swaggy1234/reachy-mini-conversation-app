"""Fit a fixed DoA offset from independent, operator-labelled captures."""

from __future__ import annotations
import json
import math
import argparse
import statistics
from pathlib import Path
from dataclasses import asdict, dataclass


def _number(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _wrap(rad: float) -> float:
    return math.remainder(rad, math.tau)


@dataclass(frozen=True)
class Calibration:
    """Fixed DoA offset and whether it passed held-out validation."""

    offset_rad: float = 0.0
    source: str = "unvalidated zero offset"
    validated: bool = False

    @classmethod
    def load(cls, path: Path) -> Calibration:
        """Load a validated calibration JSON, rejecting invalid or unvalidated files."""
        data = json.loads(path.read_text())
        offset = data.get("offset_rad")
        if data.get("schema") != 1 or data.get("validated") is not True or not _number(offset) or abs(offset) > 0.7:
            raise ValueError("Invalid or unvalidated calibration artifact")
        return cls(float(offset), f"controlled fit + held-out validation ({path.name})", True)

    def status(self) -> dict:
        """Return the calibration fields plus a locked flag."""
        return {**asdict(self), "locked": True}


def _observations(capture: dict, references: dict) -> tuple[dict, set]:
    observed = {}
    stamps = set()
    headings = []
    for condition, expected in references.items():
        rows = capture.get(condition, {}).get("samples", [])
        angles = []
        for row in rows:
            sample, angle = row.get("received_mono"), row.get("angle_deg")
            context = row.get("context") or {}
            pose_stamp, head, body = (context.get(k) for k in ("monotonic", "head_yaw", "body_yaw"))
            if not all(_number(v) for v in (sample, pose_stamp, head, body)) or not 0 <= sample - pose_stamp <= 0.65:
                continue
            headings.append((head, body))
            if row.get("error") or row.get("speech_detected") is not True:
                continue
            if not _number(angle) or not 0 <= angle <= 180 or sample in stamps:
                continue
            angles.append(angle)
            stamps.add(sample)
        if len(angles) < 5:
            raise ValueError(f"{condition}: need at least five flagged polls with fresh measured pose")
        if max(angles) - min(angles) > 20:
            raise ValueError(f"{condition}: flagged directions spread by more than 20°")
        observed[condition] = (expected, statistics.median(angles), len(angles), max(angles) - min(angles))
    if any(
        abs(_wrap(yaw - reference)) > math.radians(3)
        for heading in headings
        for yaw, reference in zip(heading, headings[0])
    ):
        raise ValueError("Measured head or body yaw changed by more than 3° from the initial pose")
    return observed, stamps


def fit_calibration(training: dict, validation: dict, references: dict) -> dict:
    """Fit a median DoA offset on training captures and report it against held-out captures."""
    if set(references) != {"left", "front", "right"} or not (
        0 <= references["left"] <= 60 and references["front"] == 90 and 120 <= references["right"] <= 180
    ):
        raise ValueError("Specify known left (0–60°), front (90°), and right (120–180°) array references")
    train, train_stamps = _observations(training, references)
    check, check_stamps = _observations(validation, references)
    if train_stamps & check_stamps:
        raise ValueError("Training and validation must use independent captures")
    residuals = [raw - expected for expected, raw, _, _ in train.values()]
    offset_deg = statistics.median(residuals)
    if abs(offset_deg) > math.degrees(0.7) or max(residuals) - min(residuals) > 20:
        raise ValueError("Training positions disagree with a single bounded offset")

    def report(values: dict) -> dict:
        return {
            key: {
                "expected_deg": expected,
                "raw_deg": raw,
                "calibrated_deg": raw - offset_deg,
                "raw_error_deg": raw - expected,
                "calibrated_error_deg": raw - offset_deg - expected,
                "flagged_polls": count,
                "spread_deg": spread,
            }
            for key, (expected, raw, count, spread) in values.items()
        }

    held = report(check)
    raw_errors = [abs(row["raw_error_deg"]) for row in held.values()]
    corrected = [abs(row["calibrated_error_deg"]) for row in held.values()]
    accepted = max(corrected) <= 15 and sum(corrected) <= sum(raw_errors) + 0.5
    return {
        "schema": 1,
        "validated": accepted,
        "locked": True,
        "offset_rad": math.radians(offset_deg),
        "training": report(train),
        "held_out": held,
    }


def main() -> int:
    """Fit a calibration from the CLI captures and write it only if validated."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validate", type=Path, required=True)
    parser.add_argument("--left-deg", type=float, required=True)
    parser.add_argument("--right-deg", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = fit_calibration(
            json.loads(args.train.read_text()),
            json.loads(args.validate.read_text()),
            {"left": args.left_deg, "front": 90, "right": args.right_deg},
        )
        rendered = json.dumps(report, indent=2)
        print(rendered)
        if not report["validated"]:
            return 1
        with args.output.open("x") as stream:
            stream.write(rendered + "\n")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
