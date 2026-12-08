"""Controlled v1 vs v2 comparison on one frozen set of frames (operator 2026-12-08).

Both versions' cached replay frames (``replay_validate.py`` pickles) must cover exactly the same frames: the
script refuses to compare unless the timestamps and rule labels match one for one. The frozen logs and their
SHA-256 sums live in ``results/frozen_eval/logs``. No model is run here; it only reads cached predictions.

  .venv/bin/python compare_frozen.py --v1 results/frozen_eval/v1 --v2 results/frozen_eval/v2
"""

from __future__ import annotations
import json
import pickle
import argparse
from pathlib import Path
from collections import Counter

import replay_validate as rv


SESSIONS = ["policy-20261208-153408", "policy-20261208-162416"]


def switches_per_min(labels: list[str], ts: list[float]) -> float:
    """Return label switches per minute, capping each frame gap at one second."""
    minutes = sum(min(b - a, 1.0) for a, b in zip(ts, ts[1:])) / 60
    return sum(a != b for a, b in zip(labels, labels[1:])) / max(minutes, 1e-6)


def version_summary(frames: list[dict]) -> dict:
    """Summarise one version's frames with model, rule and arbiter switch rates."""
    ts = [f["t"] for f in frames]
    teacher = [f["teacher"] for f in frames]
    out = rv.summarise(frames)
    out["rule_switches_per_min"] = switches_per_min(teacher, ts)
    for name in out["models"]:
        labels = [f["scored"][name][0] for f in frames]
        out["models"][name]["switches_per_min"] = switches_per_min(labels, ts)
    would = [f["would"] for f in frames]
    accepted = [w for w in would if w["source"] == "learned"]
    out["arbiter"]["accepted_frames"] = len(accepted)
    # Intervention: the hybrid would have executed something different from the rules.
    out["arbiter"]["intervention_rate"] = sum(w["would"] != w["rule"] for w in would) / max(1, len(would))
    out["arbiter"]["executed_switches_per_min"] = switches_per_min([w["would"] for w in would], ts)
    out["arbiter"]["fallback_reasons_detailed"] = dict(Counter(w["reason"] for w in would).most_common(8))
    return out


def main() -> None:
    """Compare cached v1 and v2 replay frames on the frozen sessions and write the report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--v1", required=True)
    parser.add_argument("--v2", required=True)
    parser.add_argument("--out", default="results/frozen_eval/comparison.json")
    args = parser.parse_args()
    report: dict = {"controlled": True, "sessions": {}, "checksums": None}
    sums = Path("results/frozen_eval/SHA256SUMS")
    if sums.exists():
        report["checksums"] = sums.read_text().strip().splitlines()
    every = {"v1": [], "v2": []}
    for sid in SESSIONS:
        a = pickle.loads((Path(args.v1) / f"frames_{sid}.pkl").read_bytes())
        b = pickle.loads((Path(args.v2) / f"frames_{sid}.pkl").read_bytes())
        same = len(a) == len(b) and all(x["t"] == y["t"] and x["teacher"] == y["teacher"] for x, y in zip(a, b))
        if not same:
            raise SystemExit(f"{sid}: v1 has {len(a)} frames, v2 {len(b)}; not identical, refusing to compare")
        report["sessions"][sid] = {
            "frames": len(a),
            "first_t": a[0]["t"],
            "last_t": a[-1]["t"],
            "v1": version_summary(a),
            "v2": version_summary(b),
        }
        every["v1"] += a
        every["v2"] += b
    report["all"] = {
        "frames": len(every["v1"]),
        "v1": version_summary(every["v1"]),
        "v2": version_summary(every["v2"]),
    }
    Path(args.out).write_text(json.dumps(report, indent=2, default=float))
    allr = report["all"]
    per_session = ", ".join(f"{s}: {v['frames']:,}" for s, v in report["sessions"].items())
    print(f"identical frozen frames: {allr['frames']:,} ({per_session})")
    print(f"rule switches/min {allr['v1']['rule_switches_per_min']:.2f}")
    for name in ("rf", "mlp", "gru"):
        r1, r2 = allr["v1"]["models"][name], allr["v2"]["models"][name]
        print(
            f"  {name:4s} agreement {r1['agreement']:.3f} -> {r2['agreement']:.3f}   ECE {r1['ece']:.3f} -> {r2['ece']:.3f}"
            f"   switches/min {r1['switches_per_min']:.1f} -> {r2['switches_per_min']:.1f}"
        )
    for v in ("v1", "v2"):
        ar = allr[v]["arbiter"]
        print(
            f"  {v} arbiter: would accept {ar['would_accept_rate']:.1%}, agreement when accepted "
            f"{ar['agreement_when_accepted']:.3f}, intervention {ar['intervention_rate']:.2%}, executed switches/min "
            f"{ar['executed_switches_per_min']:.2f}; fallbacks {ar['fallback_reasons']}"
        )
    for sid, s in report["sessions"].items():
        print(
            f"  {sid}: "
            + "; ".join(
                f"{n} {s['v1']['models'][n]['agreement']:.3f}->{s['v2']['models'][n]['agreement']:.3f}"
                for n in ("rf", "mlp", "gru")
            )
        )


if __name__ == "__main__":
    main()
