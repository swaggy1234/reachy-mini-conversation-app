"""How well the independent people memory counts the room, scored against the teacher's own count.

The teacher's ``n_remembered`` (GroupFraming) is used only as a reference here, never as a model input.

Usage: policy_training/.venv/bin/python policy_training/eval_people_memory.py [SESSION ...]
"""

from __future__ import annotations
import os
import sys
import glob
import json
from pathlib import Path
from collections import Counter

import numpy as np
import independent_features as indf


def run(path: str) -> dict:
    """Compare v1 and v2 people-memory counts against the logged ``n_remembered`` for one session log."""
    v1, v2 = indf.FeatureStream(version=1), indf.PeopleMemory()
    i_mem = indf.FEATURES.index("mem_people")
    ref, c1, c2 = [], [], []
    prev = None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("event"):
                continue
            if prev is not None and row["t"] - prev > 10.0:
                v2 = indf.PeopleMemory()
            prev = row["t"]
            x = v1.push(row)
            v2.update(row["t"], float(row.get("head_yaw") or 0.0), row.get("faces") or [], row.get("capture_head_yaw"))
            if isinstance(row.get("n_remembered"), (int, float)):
                ref.append(int(row["n_remembered"]))
                c1.append(int(x[i_mem]))
                c2.append(len(v2.confirmed()))
    ref, c1, c2 = map(np.array, (ref, c1, c2))

    def score(c: np.ndarray) -> dict:
        def bucket(a):  # 0, 1, 2-3, 4+
            return np.minimum(np.where(a >= 4, 4, np.where(a >= 2, 2, a)), 4)

        return {
            "exact": float(np.mean(c == ref)),
            "within_1": float(np.mean(abs(c - ref) <= 1)),
            "same_group_size": float(np.mean(bucket(c) == bucket(ref))),
            "mean_error": float(np.mean(c - ref)),
            "overcount_rate": float(np.mean(c > ref)),
        }

    return {
        "frames": int(len(ref)),
        "reference_counts": dict(Counter(ref.tolist())),
        "v1_old_memory": score(c1),
        "v2_people_memory": score(c2),
    }


def main() -> None:
    """Evaluate people memory on the named (or all) policy logs and write the results JSON."""
    names = sys.argv[1:] or [
        Path(p).stem for p in sorted(glob.glob(os.path.expanduser("~/reachy_policy_logs/policy-*.jsonl")))
    ]
    out = {}
    for name in names:
        out[name] = run(os.path.expanduser(f"~/reachy_policy_logs/{name}.jsonl"))
        r = out[name]
        print(f"{name}: {r['frames']:,} frames  ref {r['reference_counts']}")
        for k in ("v1_old_memory", "v2_people_memory"):
            s = r[k]
            print(
                f"   {k:17s} exact {s['exact']:.1%}  within 1 {s['within_1']:.1%}  group-size bucket {s['same_group_size']:.1%}"
                f"  mean error {s['mean_error']:+.2f}  overcount {s['overcount_rate']:.1%}"
            )
    dest = Path(__file__).parent / "results" / "people_memory.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
