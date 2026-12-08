"""Offline evaluation of a limited hybrid policy: the GRU proposes, the rules validate (operator 2026-12-08).

Simulated on replayed held-out logs (``replay_validate.py`` frame caches); nothing here touches the robot.

Hybrid rule, per frame:
  * Protected situations are always rule-based: co-hosting (audience address), wake orientation, voice seek,
    look-around survey, face acquisition, operator off screen, unknown/unsupported behaviours. If the rule
    behaviour is not in the allowed set, the rules decide.
  * Otherwise the GRU's label is a proposal. It is accepted only if it is in the allowed set, its calibrated
    confidence reaches ``tau`` and the same label has been proposed for at least ``persist_s``.
  * The executed behaviour is the accepted proposal, else the rule behaviour (fallback, with a reason).

Thresholds and the allowed set are chosen on the **validation** split (first half, by time, of the calibration
session) and then frozen; the **test** split (its second half plus the other held-out sessions) is scored once.

Pre-registered acceptance criteria (all must hold on the test split; fixed before looking at test results):
  C1  accepted proposals agree with the rule policy on >= 97% of frames
  C2  executed behaviour switches/min <= 1.25 x the rule policy's
  C3  every allowed class: precision of accepted proposals >= 95% with >= 200 test frames
  C4  no accepted proposal in a protected situation (by construction; verified)
  C5  added latency: median delay of an accepted transition vs the rule's own transition <= 0.5 s
  C6  learned assistance covers >= 20% of eligible frames (otherwise it does nothing useful)
The labels are the rule policy's own decisions, so agreement measures imitation; a hybrid that meets them is
at best as good as the rules. Only operator corrections (Bad Gaze with a desired label) could show it is better.
"""

from __future__ import annotations
import json
import pickle
import argparse
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
CANDIDATES = ["One person", "Waiting / listening", "Group turn-taking", "Holding on a talker", "Crowd pan"]
PROTECTED_RAW = {"presenting_to_audience", "audio_first_orientation", "group_voice_seek", "group_survey"}
CRITERIA = {
    "C1_agreement": 0.97,
    "C2_switch_ratio": 1.25,
    "C3_class_precision": 0.95,
    "C3_min_frames": 200,
    "C5_latency_s": 0.5,
    "C6_coverage": 0.20,
}
TAUS = [0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99]
PERSISTS = [0.0, 0.25, 0.5, 0.75, 1.0]


def protected(f: dict) -> str | None:
    """Return why a frame must stay rule-driven (protected or unsupported), or None."""
    c = f["ctx"]
    if f["raw"] in PROTECTED_RAW:
        return f"protected behaviour: {f['raw']}"
    if c.get("acquiring_face"):
        return "protected: face acquisition"
    if c.get("survey"):
        return "protected: survey"
    if c.get("offscreen"):
        return "protected: operator off screen"
    if f["teacher"] not in CANDIDATES:
        return "unsupported rule behaviour"
    return None


def simulate(frames: list[dict], allowed: set[str], tau: float, persist_s: float, temperature: float = 1.0) -> dict:
    """Simulate the executed behaviour and reason per frame and return its metrics; GRU confidence re-scaled with ``temperature``."""
    out = []
    label, since, prev_t = None, None, None
    for f in frames:
        t = f["t"]
        if prev_t is not None and t - prev_t > 10.0:
            label, since = None, None  # Gap in the log: persistence restarts.
        prev_t = t
        if f.get("gru_logits") is not None and temperature != 1.0:
            z = np.asarray(f["gru_logits"]) / temperature
            p = np.exp(z - z.max())
            p /= p.sum()
            k = int(p.argmax())
            g, conf = f["classes"][k], float(p[k])
        else:
            g, conf = f["scored"]["gru"]
        if g != label:
            label, since = g, t
        why = protected(f)
        if why is None:
            if g not in allowed:
                why = f"proposal not allowed: {g}"
            elif f["teacher"] not in allowed:
                why = f"rule behaviour not delegated: {f['teacher']}"
            elif conf < tau:
                why = "abstain: low confidence"
            elif t - since < persist_s:
                why = "abstain: not persistent"
        out.append(
            {
                "t": t,
                "rule": f["teacher"],
                "proposal": g,
                "conf": conf,
                "accepted": why is None,
                "executed": g if why is None else f["teacher"],
                "reason": why or "accepted",
            }
        )
    return metrics(out, allowed)


def _switches(seq: list[str], ts: list[float]) -> float:
    if len(seq) < 2:
        return 0.0
    minutes = max(1e-6, sum(min(b - a, 1.0) for a, b in zip(ts, ts[1:])) / 60)
    return sum(a != b for a, b in zip(seq, seq[1:])) / minutes


def metrics(rows: list[dict], allowed: set[str]) -> dict:
    """Return coverage, agreement, switch, latency and per-class precision metrics for simulated frames."""
    eligible = [r for r in rows if not (r["reason"].startswith("protected") or r["reason"].startswith("unsupported"))]
    acc = [r for r in rows if r["accepted"]]
    ts = [r["t"] for r in rows]
    rule_sw = _switches([r["rule"] for r in rows], ts)
    exe_sw = _switches([r["executed"] for r in rows], ts)
    per_class = {}
    for c in sorted(allowed):
        m = [r for r in acc if r["proposal"] == c]
        per_class[c] = {
            "accepted_frames": len(m),
            "precision": float(np.mean([r["rule"] == c for r in m])) if m else None,
        }
    # False switches: executed changes the rule did not make at that frame.
    false_sw = sum(1 for a, b in zip(rows, rows[1:]) if a["executed"] != b["executed"] and a["rule"] == b["rule"])
    # Latency: for each rule transition into an allowed class, delay until the executed behaviour (if learned) matches.
    delays = []
    for i in range(1, len(rows)):
        if rows[i]["rule"] != rows[i - 1]["rule"] and rows[i]["rule"] in allowed:
            for j in range(i, min(len(rows), i + 200)):
                if rows[j]["executed"] == rows[i]["rule"]:
                    delays.append(rows[j]["t"] - rows[i]["t"])
                    break
    rare = [
        r
        for r in acc
        if r["rule"] in {"Holding on a talker", "Crowd pan", "Co-host: audience"} and r["proposal"] != r["rule"]
    ]
    reasons: dict[str, int] = {}
    for r in rows:
        key = r["reason"].split(":")[0]
        reasons[key] = reasons.get(key, 0) + 1
    protected_accepts = sum(1 for r in acc if r["reason"].startswith("protected"))
    return {
        "frames": len(rows),
        "eligible": len(eligible),
        "accepted": len(acc),
        "coverage": len(acc) / max(1, len(eligible)),
        "agreement_when_accepted": float(np.mean([r["proposal"] == r["rule"] for r in acc])) if acc else None,
        "executed_agreement_overall": float(np.mean([r["executed"] == r["rule"] for r in rows])) if rows else None,
        "rule_switches_per_min": rule_sw,
        "executed_switches_per_min": exe_sw,
        "switch_ratio": exe_sw / rule_sw if rule_sw else None,
        "false_switches": false_sw,
        "latency_median_s": float(np.median(delays)) if delays else None,
        "latency_p90_s": float(np.percentile(delays, 90)) if delays else None,
        "rare_behaviour_errors": len(rare),
        "per_class": per_class,
        "reasons": reasons,
        "protected_accepts": protected_accepts,
    }


def check(m: dict, allowed: set[str]) -> dict:
    """Return pass/fail for acceptance criteria C1-C6."""
    c3 = (
        all(
            (m["per_class"][c]["precision"] or 0) >= CRITERIA["C3_class_precision"]
            and m["per_class"][c]["accepted_frames"] >= CRITERIA["C3_min_frames"]
            for c in allowed
        )
        if allowed
        else False
    )
    return {
        "C1": m["agreement_when_accepted"] is not None and m["agreement_when_accepted"] >= CRITERIA["C1_agreement"],
        "C2": m["switch_ratio"] is not None and m["switch_ratio"] <= CRITERIA["C2_switch_ratio"],
        "C3": c3,
        "C4": m["protected_accepts"] == 0,
        "C5": m["latency_median_s"] is not None and m["latency_median_s"] <= CRITERIA["C5_latency_s"],
        "C6": m["coverage"] >= CRITERIA["C6_coverage"],
    }


def choose(val: list[dict], temperature: float) -> dict:
    """Choose the allowed classes and the (tau, persist) setting on validation data only.

    Per-class reliability -> allowed set, then the (tau, persist) that passes most criteria with the highest coverage.
    """
    allowed = set()
    per_class = {}
    for c in CANDIDATES:
        base = simulate(val, {c}, 0.9, 0.5, temperature)["per_class"][c]
        per_class[c] = base
        if (
            base["precision"] is not None
            and base["precision"] >= CRITERIA["C3_class_precision"]
            and base["accepted_frames"] >= CRITERIA["C3_min_frames"]
        ):
            allowed.add(c)
    best = None
    grid = []
    for tau in TAUS:
        for persist in PERSISTS:
            m = simulate(val, allowed, tau, persist, temperature)
            ok = check(m, allowed)
            score = (sum(ok.values()), m["coverage"])
            grid.append(
                {
                    "tau": tau,
                    "persist_s": persist,
                    "passed": sum(ok.values()),
                    "coverage": m["coverage"],
                    "agreement": m["agreement_when_accepted"],
                    "switch_ratio": m["switch_ratio"],
                }
            )
            if best is None or score > best[0]:
                best = (score, tau, persist, m, ok)
    return {
        "allowed": sorted(allowed),
        "class_screen": per_class,
        "tau": best[1],
        "persist_s": best[2],
        "validation": best[3],
        "validation_checks": best[4],
        "grid": grid,
    }


def main() -> None:
    """Calibrate the hybrid on one session, test it on held-out frames and write the report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replay", default=str(HERE / "results" / "replay_v2"))
    parser.add_argument("--calibrate", default="policy-20261208-153408")
    parser.add_argument("--test", nargs="*", default=["policy-20261208-162416"])
    parser.add_argument("--out", default=str(HERE / "results" / "hybrid"))
    args = parser.parse_args()
    rdir, out = Path(args.replay), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((rdir / "replay_report.json").read_text())
    temperature = float((report.get("gru_temperature") or {}).get("temperature", 1.0))
    cal = pickle.loads((rdir / f"frames_{args.calibrate}.pkl").read_bytes())
    half = len(cal) // 2
    val, test_parts = cal[:half], {f"{args.calibrate} (second half)": cal[half:]}
    for sid in args.test:
        test_parts[sid] = pickle.loads((rdir / f"frames_{sid}.pkl").read_bytes())
    chosen = choose(val, temperature)
    allowed = set(chosen["allowed"])
    result = {"criteria": CRITERIA, "temperature": temperature, "chosen_on_validation": chosen, "test": {}}
    for name, frames in test_parts.items():
        m = simulate(frames, allowed, chosen["tau"], chosen["persist_s"], temperature)
        result["test"][name] = {"metrics": m, "checks": check(m, allowed)}
    allf = [f for fr in test_parts.values() for f in fr]
    m = simulate(allf, allowed, chosen["tau"], chosen["persist_s"], temperature)
    result["test"]["all test"] = {"metrics": m, "checks": check(m, allowed)}
    result["passes"] = bool(allowed) and all(result["test"]["all test"]["checks"].values())
    (out / "hybrid_report.json").write_text(json.dumps(result, indent=2, default=float))
    print(
        f"allowed (validation screen): {chosen['allowed'] or 'none'}; tau {chosen['tau']}, persist {chosen['persist_s']} s, T {temperature:.2f}"
    )
    for c, v in chosen["class_screen"].items():
        print(
            f"  screen {c:22s} accepted {v['accepted_frames']:6d}  precision {v['precision'] if v['precision'] is None else round(v['precision'], 3)}"
        )
    for name, r in result["test"].items():
        mm = r["metrics"]
        print(
            f"[{name}] coverage {mm['coverage']:.1%} agree {mm['agreement_when_accepted']} "
            f"switch/min {mm['executed_switches_per_min']:.2f} vs rule {mm['rule_switches_per_min']:.2f} "
            f"false sw {mm['false_switches']} latency {mm['latency_median_s']} rare err {mm['rare_behaviour_errors']} "
            f"checks {r['checks']}"
        )
    print("PASSES" if result["passes"] else "DOES NOT PASS: keep shadow deployment")


if __name__ == "__main__":
    main()
