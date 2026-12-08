"""Behaviour cloning for Reachy Mini's gaze policy: train a model to copy the hand-written rules.

Reads the per-frame logs written by the app (``REACHY_MINI_POLICY_LOG=1`` -> ``~/reachy_policy_logs/*.jsonl``),
turns each frame into features (what Reachy saw and heard) and a label (the behaviour the rules chose), trains a
classifier, and reports how often it agrees with the rules on held-out data.

Honest evaluation:
  * Test data is whole 30-second blocks, never single frames: neighbouring frames are near-duplicates, so a random
    frame split would leak the answer and inflate agreement.
  * A "majority" baseline (always guess the most common behaviour) is reported next to the model.
  * Agreement is reported per behaviour, because the data is imbalanced.
  * "Bad gaze" rows (operator corrections) are counted and listed; they are not used as labels yet.

Usage (from the repo root):
  policy_training/.venv/bin/python policy_training/train_policy.py [--logs DIR] [--out policy_training/results]
"""

from __future__ import annotations
import os
import glob
import json
import math
import argparse
from pathlib import Path
from collections import Counter

import numpy as np


# The rule policy's reasons, grouped into the behaviours shown on the slides.
GROUPS = {
    "primary": "One person",
    "individual_gaze": "One person",
    "waiting_for_supported_speaker_face": "Waiting / listening",
    "waiting_for_caller_face": "Waiting / listening",
    "no_fresh_primary": "Waiting / listening",
    "stale_social_observation": "Waiting / listening",
    "no_social_decision": "Waiting / listening",
    "group_alternate": "Group turn-taking",
    "group_crowd": "Crowd pan",
    "group_speaker": "Holding on a talker",
    "group_voice_seek": "Seeking an unseen voice",
    "presenting_to_audience": "Co-host: audience",
    "group_survey": "Look-around survey",
    "audio_first_orientation": "Wake turn",
    "arrival_group_center": "One person",
    "engaged_glance": "Group turn-taking",
}
BLOCK_S = 30.0
TEST_EVERY = 5  # Every 5th 30-s block is held out (20% of the time, spread across every session).
MIN_TEST_ROWS = 30  # Behaviours with fewer held-out frames are reported but flagged as too few to judge.

OPERATOR_MODES = ["off", "face", "voice", "social", "shadow"]
STATES = [
    "IDLE_LISTENING",
    "SPEAKER_ATTENTION",
    "CONVERSATIONAL_RESPONSE",
    "GROUP_ATTENTION",
    "FACE_ACQUIRE",
    "AUDIO_SEEK",
]
FEATURES = (
    [
        "n_visible",
        "n_fresh",
        "n_known",
        "n_remembered",
        "big_area",
        "big_cx",
        "big_cy",
        "spread_cx",
        "speaker_present",
        "speaker_in_view",
        "primary_present",
        "speech_heard",
        "speech_offset",
        "responding",
        "head_yaw",
        "body_yaw",
        "group_enabled",
        "acquiring_face",
        "offscreen",
        "survey",
    ]
    + [f"mode_{m}" for m in OPERATOR_MODES]
    + [f"state_{s}" for s in STATES]
)


def _num(value: object, default: float = 0.0) -> float:
    return (
        float(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        else default
    )


def features(row: dict) -> list[float]:
    """Return the 31-value feature vector for one log row (faces, speech, motion, mode and state)."""
    faces = row.get("faces") or []
    fresh = [f for f in faces if f.get("fresh")]
    big = max(faces, key=lambda f: _num(f.get("area")), default=None)
    ids = {f.get("id") for f in faces}
    head = _num(row.get("head_yaw"))
    speech = row.get("speech_yaw")
    offset = abs(math.remainder(_num(speech) - head, math.tau)) if isinstance(speech, (int, float)) else 0.0
    xs = [_num(f.get("cx")) for f in faces]
    return (
        [
            len(faces),
            len(fresh),
            sum(bool(f.get("known")) for f in faces),
            _num(row.get("n_remembered")),
            _num(big.get("area")) if big else 0.0,
            _num(big.get("cx"), 0.5) if big else 0.5,
            _num(big.get("cy"), 0.5) if big else 0.5,
            (max(xs) - min(xs)) if len(xs) > 1 else 0.0,
            float(row.get("speaker_track") is not None),
            float(row.get("speaker_track") in ids),
            float(row.get("primary_track") is not None),
            float(isinstance(speech, (int, float))),
            offset,
            float(bool(row.get("responding"))),
            head,
            _num(row.get("body_yaw")),
            float(bool(row.get("group_enabled"))),
            float(bool(row.get("acquiring_face"))),
            float(bool(row.get("offscreen"))),
            float(bool(row.get("survey"))),
        ]
        + [float(row.get("operator_mode") == m) for m in OPERATOR_MODES]
        + [float(row.get("interaction_state") == s) for s in STATES]
    )


def load(log_dir: str) -> tuple[list[dict], list[dict], list[str]]:
    """Load labelled rows with 30-s block ids, plus corrections and the log file list."""
    rows, corrections, files = [], [], sorted(glob.glob(os.path.join(os.path.expanduser(log_dir), "*.jsonl")))
    for path in files:
        start = None
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # A partly written last line.
                if row.get("event"):
                    corrections.append(row)
                    continue
                label = GROUPS.get(row.get("behaviour") or "", None)
                if label is None:
                    continue
                start = row["t"] if start is None else start
                row["_label"], row["_block"] = label, f"{Path(path).stem}:{int((row['t'] - start) // BLOCK_S)}"
                rows.append(row)
    return rows, corrections, files


def main() -> None:
    """Train and test the random-forest policy baseline on a temporal block split and write metrics and charts."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--logs", default="~/reachy_policy_logs")
    parser.add_argument("--out", default=str(Path(__file__).parent / "results"))
    args = parser.parse_args()
    from sklearn.metrics import confusion_matrix
    from sklearn.ensemble import RandomForestClassifier

    rows, corrections, files = load(args.logs)
    if len(rows) < 200:
        raise SystemExit(f"Only {len(rows)} labelled frames in {args.logs}; record more first.")
    blocks = sorted({r["_block"] for r in rows})
    test_blocks = {b for i, b in enumerate(blocks) if i % TEST_EVERY == TEST_EVERY - 1}
    train = [r for r in rows if r["_block"] not in test_blocks]
    test = [r for r in rows if r["_block"] in test_blocks]
    x_train, y_train = np.array([features(r) for r in train]), [r["_label"] for r in train]
    x_test, y_test = np.array([features(r) for r in test]), [r["_label"] for r in test]

    model = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=-1
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    majority = Counter(y_train).most_common(1)[0][0]

    labels = [label for label, _ in Counter(r["_label"] for r in rows).most_common()]
    per = {}
    for label in labels:
        idx = [i for i, y in enumerate(y_test) if y == label]
        per[label] = {
            "test_frames": len(idx),
            "train_frames": sum(y == label for y in y_train),
            "agreement": (sum(predicted[i] == label for i in idx) / len(idx)) if idx else None,
            "enough_data": len(idx) >= MIN_TEST_ROWS,
        }
    overall = float(np.mean([p == y for p, y in zip(predicted, y_test)]))
    baseline = float(np.mean([majority == y for y in y_test]))
    judged = [v["agreement"] for v in per.values() if v["enough_data"]]
    balanced = float(np.mean(judged)) if judged else None
    importance = sorted(zip(FEATURES, model.feature_importances_), key=lambda kv: -kv[1])[:8]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = {
        "log_files": [Path(f).name for f in files],
        "frames": len(rows),
        "minutes": round(sum(1 for _ in rows) / 18.0 / 60.0, 1),
        "train_frames": len(train),
        "test_frames": len(test),
        "test_blocks": len(test_blocks),
        "block_s": BLOCK_S,
        "overall_agreement": overall,
        "majority_baseline": baseline,
        "majority_label": majority,
        "balanced_agreement": balanced,
        "per_behaviour": per,
        "top_features": [[name, round(float(v), 3)] for name, v in importance],
        "corrections": [
            {"t": c.get("t"), "note": c.get("note"), "behaviour": c.get("behaviour")} for c in corrections
        ],
        "confusion": {"labels": labels, "matrix": confusion_matrix(y_test, predicted, labels=labels).tolist()},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    _charts(metrics, out)

    print(
        f"{len(rows)} frames from {len(files)} logs; train {len(train)}, test {len(test)} ({len(test_blocks)} blocks of {BLOCK_S:.0f} s)"
    )
    print(f"Agreement with the rules: {overall:.1%}   (always guessing '{majority}': {baseline:.1%})")
    if balanced is not None:
        print(f"Average per-behaviour agreement: {balanced:.1%}")
    for label, v in per.items():
        score = "  n/a" if v["agreement"] is None else f"{v['agreement']:6.1%}"
        flag = "" if v["enough_data"] else "   (too few test frames to judge)"
        print(f"  {label:26s} {score}   test {v['test_frames']:5d}  train {v['train_frames']:5d}{flag}")
    print(f"Operator 'Bad gaze' corrections logged: {len(corrections)}")
    print(f"Wrote {out / 'metrics.json'}, {out / 'agreement.png'}, {out / 'confusion.png'}")


def _charts(metrics: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per = metrics["per_behaviour"]
    names = [n for n in per if per[n]["agreement"] is not None][::-1]
    values = [per[n]["agreement"] * 100 for n in names]
    colors = ["#F2A541" if per[n]["enough_data"] else "#C9CED3" for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.barh(names, values, color=colors)
    ax.axvline(metrics["majority_baseline"] * 100, color="#6B7A86", linestyle="--", linewidth=1)
    ax.text(
        metrics["majority_baseline"] * 100 + 1, len(names) - 0.5, "always-guess baseline", color="#6B7A86", fontsize=8
    )
    for i, v in enumerate(values):
        ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=9)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Held-out frames where the model chose the same behaviour as the rules (%)")
    ax.set_title(
        f"Behaviour cloning: {metrics['overall_agreement']:.0%} overall agreement (grey = too few test frames)"
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "agreement.png")
    plt.close(fig)

    labels, matrix = metrics["confusion"]["labels"], np.array(metrics["confusion"]["matrix"], dtype=float)
    norm = matrix / np.maximum(1, matrix.sum(axis=1, keepdims=True))
    fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
    ax.imshow(norm, cmap="Oranges", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("Model chose")
    ax.set_ylabel("Rules chose")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if matrix[i, j]:
                ax.text(
                    j,
                    i,
                    f"{norm[i, j]:.0%}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if norm[i, j] > 0.6 else "black",
                )
    ax.set_title("Where the model and the rules disagree (rows sum to 100%)")
    fig.tight_layout()
    fig.savefig(out / "confusion.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
