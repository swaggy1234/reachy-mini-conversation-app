"""Richer social-attention targets from the policy logs, with label-availability reporting (operator 2026-12-08).

The current models predict one of six coarse behaviours. This builds the finer targets a future model would
need, *from the rule policy's decisions* (teacher labels) and the operator's Bad Gaze corrections, and reports
how many examples of each exist. It trains nothing and claims nothing has been learned: a target is only
"ready" once it has enough examples spread over enough sessions (see ``READY``).

Targets per frame (all teacher-derived unless noted):
  participant      which person the rules looked at (track id), or none
  maintain_switch  "switch" on frames where the teacher's target changed (debounced), else "maintain"
  glance_cohost    during an audience address: a look back at the co-host vs the audience. Needs schema-2
                   logs (``obs.presenter_partner``); older logs are reported as unavailable.
  dwell_s          how long the teacher held the target it is leaving (one value per switch)
  group_mode       "turn-taking" (group_alternate / engaged_glance) vs "pan" (group_crowd) in groups
  correction       operator Bad Gaze ``desired`` alternative (human label, not teacher); schema-2 only

Writes ``results/richer_targets/<session>.jsonl`` rows and a ``availability.json`` report.
"""

from __future__ import annotations
import os
import glob
import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict


HERE = Path(__file__).parent
READY = {"min_examples": 300, "min_sessions": 3}  # Per class; below this the target is reported as insufficient.
SWITCH_DEBOUNCE_S = 0.3
TURN_TAKING = {"group_alternate", "engaged_glance"}
PAN = {"group_crowd"}


def build(path: Path) -> tuple[list[dict], dict]:
    """Derive per-frame participant, debounced maintain/switch, group-mode and glance targets from one log."""
    rows, corrections = [], []
    prev_target, pending, pending_at, since = None, None, None, None
    schema2 = False
    for line in path.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("event"):
            corrections.append({"t": r.get("t"), "desired": r.get("desired"), "was": r.get("behaviour")})
            continue
        t, behaviour, target = r["t"], r.get("behaviour"), r.get("target")
        obs = r.get("obs")
        schema2 |= obs is not None
        person = target if isinstance(target, int) and target >= 0 else None
        out = {"t": t, "participant": person, "maintain_switch": "maintain", "group_mode": None, "glance_cohost": None}
        # Debounced switch: the new target must persist SWITCH_DEBOUNCE_S before it counts.
        if target != prev_target:
            if pending != target:
                pending, pending_at = target, t
            if t - pending_at >= SWITCH_DEBOUNCE_S:
                out["maintain_switch"] = "switch"
                out["dwell_s"] = (pending_at - since) if since is not None else None
                prev_target, since, pending = target, pending_at, None
        else:
            pending = None
        if since is None:
            since = t
        if behaviour in TURN_TAKING:
            out["group_mode"] = "turn-taking"
        elif behaviour in PAN:
            out["group_mode"] = "pan"
        if behaviour == "presenting_to_audience" and obs is not None:
            partner = obs.get("presenter_partner")
            out["glance_cohost"] = "co-host" if partner is not None and target == partner else "audience"
        rows.append(out)
    return rows, {"schema2": schema2, "corrections": corrections}


def main() -> None:
    """Write richer per-frame targets for every policy log and report per-class availability."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--logs", default="~/reachy_policy_logs")
    parser.add_argument("--out", default=str(HERE / "results" / "richer_targets"))
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, Counter] = defaultdict(Counter)
    sessions: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    dwell: list[float] = []
    per_session = {}
    for path in sorted(glob.glob(os.path.join(os.path.expanduser(args.logs), "policy-*.jsonl"))):
        sid = Path(path).stem
        rows, meta = build(Path(path))
        with (out_dir / f"{sid}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        for row in rows:
            for key in ("maintain_switch", "group_mode", "glance_cohost"):
                if row.get(key) is not None:
                    counts[key][row[key]] += 1
                    sessions[key][row[key]].add(sid)
            if row.get("participant") is not None:
                counts["participant"]["a person"] += 1
                sessions["participant"]["a person"].add(sid)
            if row.get("dwell_s") is not None:
                dwell.append(row["dwell_s"])
        for c in meta["corrections"]:
            label = c["desired"] or "(no desired label)"
            counts["correction"][label] += 1
            sessions["correction"][label].add(sid)
        per_session[sid] = {"frames": len(rows), "schema2": meta["schema2"], "corrections": len(meta["corrections"])}
    report = {
        "ready_rule": READY,
        "sessions": per_session,
        "targets": {},
        "trained": False,
        "note": "Availability only. No model has been trained on these targets.",
    }
    for key, ctr in counts.items():
        classes = {}
        for label, n in ctr.most_common():
            ns = len(sessions[key][label])
            classes[label] = {
                "examples": n,
                "sessions": ns,
                "ready": n >= READY["min_examples"] and ns >= READY["min_sessions"],
            }
        report["targets"][key] = {
            "classes": classes,
            "ready": bool(classes) and all(c["ready"] for c in classes.values()),
        }
    if "glance_cohost" not in report["targets"]:
        report["targets"]["glance_cohost"] = {
            "classes": {},
            "ready": False,
            "note": "needs schema-2 logs (obs.presenter_partner)",
        }
    if dwell:
        dwell.sort()
        report["targets"]["dwell_s"] = {
            "switches": len(dwell),
            "median_s": dwell[len(dwell) // 2],
            "p90_s": dwell[int(0.9 * (len(dwell) - 1))],
            "ready": len(dwell) >= READY["min_examples"],
        }
    (out_dir / "availability.json").write_text(json.dumps(report, indent=2))
    for key, info in report["targets"].items():
        print(
            f"{key:16s} {'READY' if info['ready'] else 'insufficient':12s} "
            + ", ".join(f"{k}: {v['examples']} ({v['sessions']} sess)" for k, v in info.get("classes", {}).items())
            + (f" switches {info['switches']}, median {info['median_s']:.1f}s" if key == "dwell_s" else "")
            + (f" {info['note']}" if info.get("note") else "")
        )


if __name__ == "__main__":
    main()
