r"""Replay validation of the read-only shadow policy, sliced by scenario (operator 2026-12-08).

Replays held-out policy logs through exactly the code the live shadow runs (``shadow_policy.Shadow``: the same
``FeatureStream``, models and arbiter), then reports, per model:

* agreement with the rule policy, overall and per scenario slice: group size (1, 2-3, 4+), co-hosting (the
  rule policy was addressing an audience), speaker changes, interruptions (speech while Reachy answers) and
  temporary face disappearance (fewer faces in view than remembered, shortly after they were visible);
* calibration: expected calibration error (ECE) of each model's confidence; the GRU's softmax temperature is fit
  on the first half of the calibration session and evaluated on the second half (no peeking);
* the hybrid arbiter's would-accept rate, and agreement with the rules on the frames it would accept.

Agreement with the rules measures imitation, not whether the behaviour was socially right. Nothing here touches
the robot; it reads log files only.

  .venv/bin/python replay_validate.py --sessions policy-20261208-153408 policy-20261208-162416 \
      --calibrate policy-20261208-153408 --out results/replay
"""

from __future__ import annotations
import os
import json
import math
import time
import pickle
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import train_policy as tp
import shadow_policy as sp


HERE = Path(__file__).parent


def scenarios(row: dict, hist: dict) -> list[str]:
    """Scenario tags for one frame, from inputs and the recent past only (labels used only for co-hosting)."""
    tags = []
    n = int(row.get("n_visible") or 0)
    tags.append(
        "group: nobody in view" if n == 0 else "group: 1" if n == 1 else "group: 2-3" if n <= 3 else "group: 4+"
    )
    t = row["t"]
    if (
        row.get("behaviour") == "presenting_to_audience"
        or (row.get("obs") or {}).get("interaction_mode") == "co-hosting"
    ):
        tags.append("co-hosting (audience address)")
    spk = row.get("speaker_track")
    if spk is not None and hist.get("speaker") not in (None, spk):
        hist["speaker_changed_at"] = t
    if spk is not None:
        hist["speaker"] = spk
    if t - hist.get("speaker_changed_at", -1e9) <= 2.0:
        tags.append("speaker change (2 s)")
    if row.get("responding") and row.get("speech_evidence") in {"vad_direction", "firmware_direction"}:
        tags.append("interruption (speech while answering)")
    if n > 0:
        hist["seen_n"], hist["seen_at"] = n, t
    remembered = int(row.get("n_remembered") or 0)
    if n < hist.get("seen_n", 0) and remembered > n and t - hist.get("seen_at", -1e9) <= 3.0:
        tags.append("face temporarily gone (3 s)")
    return tags


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    """Return the expected calibration error of confidences over equal-width bins."""
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """1-D grid search of the softmax temperature minimising NLL."""
    best, best_t = math.inf, 1.0
    for temp in np.exp(np.linspace(math.log(0.25), math.log(8), 60)):
        z = logits / temp
        z = z - z.max(1, keepdims=True)
        nll = -(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean()
        if nll < best:
            best, best_t = nll, float(temp)
    return best_t


def replay(path: Path, model_dir: Path, scratch: Path) -> list[dict]:
    """Replay one log through the live shadow code and return the scored rule-labelled frames."""
    shadow = sp.Shadow(path, sp.load_models(model_dir), scratch, window_s=60.0, status=None)
    frames, hist = [], {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("event"):
                continue
            prev = shadow.stream.prev_t
            x = shadow.stream.push(row)
            if prev is not None and row["t"] - prev > 10.0:
                shadow.seq.clear()
            teacher = tp.GROUPS.get(row.get("behaviour") or "")
            scored = shadow.predict(x)
            would = shadow.arbiter.decide(row["t"], teacher, scored, row)
            tags = scenarios(row, hist)
            if teacher is None:
                continue
            frames.append(
                {
                    "t": row["t"],
                    "teacher": teacher,
                    "scored": scored,
                    "would": would,
                    "tags": tags,
                    "gru_logits": getattr(shadow, "gru_logits", None),
                    "raw": row.get("behaviour"),
                    "ctx": {
                        k: row.get(k)
                        for k in (
                            "acquiring_face",
                            "survey",
                            "offscreen",
                            "responding",
                            "n_visible",
                            "n_remembered",
                            "operator_mode",
                            "group_enabled",
                            "speech_evidence",
                        )
                    },
                }
            )
    classes = list(shadow.models["gru"]["classes"]) if "gru" in shadow.models else []
    for f in frames:
        f["classes"] = classes
    return frames


def summarise(frames: list[dict]) -> dict:
    """Return per-model agreement and ECE, per-scenario agreement and arbiter accept statistics."""
    models = sorted(frames[0]["scored"]) if frames else []
    out: dict = {"frames": len(frames), "models": {}, "scenarios": {}, "arbiter": {}}
    for name in models:
        conf = np.array([f["scored"][name][1] for f in frames])
        ok = np.array([f["scored"][name][0] == f["teacher"] for f in frames], float)
        out["models"][name] = {
            "agreement": float(ok.mean()),
            "ece": ece(conf, ok),
            "mean_confidence": float(conf.mean()),
        }
    by_tag = defaultdict(list)
    for f in frames:
        for tag in f["tags"]:
            by_tag[tag].append(f)
    for tag, fs in sorted(by_tag.items()):
        out["scenarios"][tag] = {
            "frames": len(fs),
            **{name: float(np.mean([f["scored"][name][0] == f["teacher"] for f in fs])) for name in models},
        }
    accepted = [f for f in frames if f["would"]["source"] == "learned"]
    reasons = defaultdict(int)
    for f in frames:
        reasons[f["would"]["reason"].split(":")[0]] += 1
    out["arbiter"] = {
        "would_accept_rate": len(accepted) / max(1, len(frames)),
        "agreement_when_accepted": float(np.mean([f["would"]["would"] == f["teacher"] for f in accepted]))
        if accepted
        else None,
        "fallback_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        "applied": False,
    }
    return out


def main() -> None:
    """Replay the sessions, cache their frames, fit the GRU temperature on the calibration session and write the report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--logs", default="~/reachy_policy_logs")
    parser.add_argument("--sessions", nargs="+", required=True)
    parser.add_argument("--calibrate", help="session whose first half fits the GRU temperature")
    parser.add_argument("--models", default=str(HERE / "models"))
    parser.add_argument("--out", default=str(HERE / "results" / "replay"))
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / "shadow_replay"
    report: dict = {"models_dir": args.models, "generated": time.strftime("%Y-%m-%d %H:%M"), "sessions": {}}
    all_frames = []
    for sid in args.sessions:
        frames = replay(Path(os.path.expanduser(args.logs)) / f"{sid}.jsonl", Path(args.models), scratch)
        with (out_dir / f"frames_{sid}.pkl").open("wb") as handle:  # For hybrid_eval.py (no re-inference).
            pickle.dump(frames, handle)
        report["sessions"][sid] = summarise(frames)
        all_frames += frames
        if sid == args.calibrate and frames and frames[0]["gru_logits"] is not None:
            classes = frames[0]["classes"]
            usable = [f for f in frames if f["teacher"] in classes]
            half = len(usable) // 2
            logits = np.array([f["gru_logits"] for f in usable])
            y = np.array([classes.index(f["teacher"]) for f in usable])
            temp = fit_temperature(logits[:half], y[:half])

            def ece_at(t: float) -> float:
                z = logits[half:] / t
                p = np.exp(z - z.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                return ece(p.max(1), (p.argmax(1) == y[half:]).astype(float))

            report["gru_temperature"] = {
                "fit_on": f"{sid} first half ({half} frames)",
                "temperature": temp,
                "ece_second_half_T1": ece_at(1.0),
                "ece_second_half_fitted": ece_at(temp),
            }
    report["all"] = summarise(all_frames)
    (out_dir / "replay_report.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps({k: report[k] for k in ("all", "gru_temperature") if k in report}, indent=2, default=float))


if __name__ == "__main__":
    main()
