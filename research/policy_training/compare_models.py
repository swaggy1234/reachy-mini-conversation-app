"""Random forest vs a small MLP (64-32) for cloning Reachy Mini's gaze policy, plus leakage checks.

Offline only: reads the policy logs, never talks to the robot or the running app.

Same data as ``train_policy.py``: its 31 features, its six behaviours and its temporal split (every 5th
30-second block held out). The MLP additionally holds out validation blocks *from the training blocks* for
early stopping, standardises features with statistics from its training subset only, and weights classes
inversely to their training frequency.

Experiments:
  base        both models on the original logs (the random forest is retrained exactly as train_policy.py does)
  leakage     duplicate rows across the split, purged-boundary split, single-feature predictability, and
              ablation of features that come out of the rule policy's own decision
  independent both models (trained on the original logs) scored on later, never-seen sessions
  expanded    retrain with some new sessions added; score on new sessions kept out of training

Usage (from the repo root):
  policy_training/.venv/bin/python policy_training/compare_models.py \
      [--original policy-20261207-144204 policy-20261207-144925 policy-20261207-150654] \
      [--holdout SESSION ...] [--out policy_training/results/compare]
Sessions are log file stems in ~/reachy_policy_logs. Sessions that are neither original nor holdout are used
as extra training data in the "expanded" experiment.
"""

from __future__ import annotations
import copy
import json
import time
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import train_policy as tp


ORIGINAL = ["policy-20261207-144204", "policy-20261207-144925", "policy-20261207-150654"]
CLASSES = [
    "One person",
    "Waiting / listening",
    "Group turn-taking",
    "Co-host: audience",
    "Crowd pan",
    "Holding on a talker",
]
VAL_EVERY = 5  # Every 5th training block (after the test blocks are removed) is the MLP's validation set.
PATIENCE = 15
MAX_EPOCHS = 300
# Features that are outputs of the rule policy's own social decision rather than raw sensing.
DECISION_FEATURES = ["speaker_present", "speaker_in_view", "primary_present", "acquiring_face", "survey"] + [
    f"state_{s}" for s in tp.STATES
]


def load_sessions(log_dir: str) -> dict[str, list[dict]]:
    """Load labelled frames grouped by session name."""
    rows, _, _ = tp.load(log_dir)
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["_block"].split(":")[0], []).append(r)
    return out


def corrections(log_dir: str) -> list[dict]:
    """Return the operator corrections from the logs."""
    return tp.load(log_dir)[1]


def temporal_split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Exactly train_policy.py's split: every 5th 30-s block (in sorted block order) is test."""
    blocks = sorted({r["_block"] for r in rows})
    test_blocks = {b for i, b in enumerate(blocks) if i % tp.TEST_EVERY == tp.TEST_EVERY - 1}
    return [r for r in rows if r["_block"] not in test_blocks], [r for r in rows if r["_block"] in test_blocks]


def val_split(train: list[dict]) -> tuple[list[dict], list[dict]]:
    """Hold out every ``VAL_EVERY``-th training block as the MLP validation set."""
    blocks = sorted({r["_block"] for r in train})
    val_blocks = {b for i, b in enumerate(blocks) if i % VAL_EVERY == VAL_EVERY - 1}
    return [r for r in train if r["_block"] not in val_blocks], [r for r in train if r["_block"] in val_blocks]


def xy(rows: list[dict], keep: list[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return the feature matrix (optionally only columns ``keep``) and labels for ``rows``."""
    x = np.array([tp.features(r) for r in rows], dtype=float).reshape(len(rows), len(tp.FEATURES))
    return (x if keep is None else x[:, keep]), np.array([r["_label"] for r in rows])


def train_rf(x: np.ndarray, y: np.ndarray):
    """Fit the balanced 200-tree random forest baseline."""
    from sklearn.ensemble import RandomForestClassifier

    model = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=2
    )  # 2 cores: the live app shares this Mac.
    return model.fit(x, y)


class ScaledMLP:
    """StandardScaler (fit on the MLP's training subset only) + MLP(64, 32), early-stopped on validation blocks."""

    def __init__(self, scaler, mlp, history: list[dict], best_epoch: int) -> None:
        """Wrap a fitted scaler and MLP with its training history and best epoch."""
        self.scaler, self.mlp, self.history, self.best_epoch = scaler, mlp, history, best_epoch
        self.classes_ = mlp.classes_

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict labels for unscaled features."""
        return self.mlp.predict(self.scaler.transform(x))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Predict class probabilities for unscaled features."""
        return self.mlp.predict_proba(self.scaler.transform(x))


def train_mlp(x_fit: np.ndarray, y_fit: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, seed: int = 0) -> ScaledMLP:
    """Train the MLP one epoch at a time, keeping the best validation macro-F1 epoch."""
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.neural_network import MLPClassifier
    from sklearn.utils.class_weight import compute_sample_weight

    scaler = StandardScaler().fit(x_fit)
    xs, xv = scaler.transform(x_fit), scaler.transform(x_val)
    weights = compute_sample_weight("balanced", y_fit)
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=1,
        warm_start=True,
        shuffle=True,
        random_state=seed,
    )
    classes = sorted(set(y_fit))
    val_classes = [c for c in classes if c in set(y_val)]
    best, best_score, best_epoch, waited, history = None, -1.0, 0, 0, []
    import warnings

    from sklearn.exceptions import ConvergenceWarning

    for epoch in range(1, MAX_EPOCHS + 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            mlp.fit(xs, y_fit, sample_weight=weights)  # warm_start + max_iter=1: one epoch per call.
        score = f1_score(y_val, mlp.predict(xv), labels=val_classes, average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": float(mlp.loss_), "val_macro_f1": float(score)})
        if score > best_score + 1e-4:
            best, best_score, best_epoch, waited = copy.deepcopy(mlp), score, epoch, 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    return ScaledMLP(scaler, best, history, best_epoch)


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return accuracy, balanced accuracy, macro F1, per-class recall and the confusion matrix."""
    from sklearn.metrics import f1_score, recall_score, accuracy_score, confusion_matrix

    present = [c for c in CLASSES if c in set(y_true)]
    recall = recall_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    return {
        "frames": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # Mean recall over the behaviours present in this test set (sklearn's balanced accuracy).
        "balanced_accuracy": float(np.mean(recall)) if present else None,
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
        if present
        else None,
        "per_class_recall": {c: float(r) for c, r in zip(present, recall)},
        "per_class_support": {c: int((y_true == c).sum()) for c in present},
        "confusion": {"labels": CLASSES, "matrix": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()},
        "classes_present": present,
    }


def latency(model, x: np.ndarray) -> dict:
    """Per-frame latency (one row at a time, as the robot would call it) and batch throughput."""
    if hasattr(model, "n_jobs"):
        model.set_params(n_jobs=1)  # One row at a time: worker start-up would dominate (25 ms vs 5 ms measured).
    rows = x[: min(300, len(x))]
    model.predict(rows[:1])  # Warm up.
    single = []
    for i in range(len(rows)):
        start = time.perf_counter()
        model.predict(rows[i : i + 1])
        single.append((time.perf_counter() - start) * 1e3)
    start = time.perf_counter()
    model.predict(x)
    batch = (time.perf_counter() - start) * 1e6 / max(1, len(x))
    return {
        "single_frame_ms_median": float(np.median(single)),
        "single_frame_ms_p95": float(np.percentile(single, 95)),
        "batch_us_per_frame": float(batch),
    }


def fit_both(train: list[dict], keep: list[int] | None = None) -> dict:
    """Fit the RF on all training rows and the MLP on its fit/validation split."""
    x_train, y_train = xy(train, keep)
    fit, val = val_split(train)
    (x_fit, y_fit), (x_val, y_val) = xy(fit, keep), xy(val, keep)
    return {
        "rf": train_rf(x_train, y_train),
        "mlp": train_mlp(x_fit, y_fit, x_val, y_val),
        "sizes": {"rf_train": len(train), "mlp_fit": len(fit), "mlp_val": len(val)},
    }


def leakage(rows: list[dict], train: list[dict], test: list[dict]) -> dict:
    """Run split-hygiene, purged-split, single-feature and decision-feature ablation leakage checks."""
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import balanced_accuracy_score

    x_train, y_train = xy(train)
    x_test, y_test = xy(test)
    out: dict = {}
    # 1. Split hygiene.
    train_blocks, test_blocks = {r["_block"] for r in train}, {r["_block"] for r in test}
    out["block_overlap"] = len(train_blocks & test_blocks)
    train_set = {tuple(v) for v in x_train.round(4)}
    dup = sum(tuple(v) in train_set for v in x_test.round(4))
    out["test_rows_identical_to_a_train_row"] = {"count": int(dup), "fraction": dup / max(1, len(x_test))}
    # 2. Purged split: drop training frames within 5 s of any test block, so neighbouring frames can't leak.
    test_times = sorted((r["_block"].split(":")[0], r["t"]) for r in test)
    by_session: dict[str, np.ndarray] = {}
    for s, t in test_times:
        by_session.setdefault(s, []).append(t)
    by_session = {s: np.array(v) for s, v in by_session.items()}

    def near_test(r: dict) -> bool:
        ts = by_session.get(r["_block"].split(":")[0])
        if ts is None:
            return False
        i = np.searchsorted(ts, r["t"])
        return any(0 <= j < len(ts) and abs(ts[j] - r["t"]) <= 5.0 for j in (i - 1, i))

    purged = [r for r in train if not near_test(r)]
    xp, yp = xy(purged)
    rf_p = train_rf(xp, yp)
    rf_full = train_rf(x_train, y_train)
    out["purged_5s"] = {
        "dropped_train_frames": len(train) - len(purged),
        "rf_balanced_accuracy_full": float(balanced_accuracy_score(y_test, rf_full.predict(x_test))),
        "rf_balanced_accuracy_purged": float(balanced_accuracy_score(y_test, rf_p.predict(x_test))),
    }
    # 3. Single-feature predictability: a depth-3 tree on one feature at a time.
    single = []
    for j, name in enumerate(tp.FEATURES):
        tree = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0).fit(
            x_train[:, [j]], y_train
        )
        single.append((name, float(balanced_accuracy_score(y_test, tree.predict(x_test[:, [j]])))))
    single.sort(key=lambda kv: -kv[1])
    chance = 1.0 / len(set(y_test))
    out["single_feature_balanced_accuracy"] = {"chance": chance, "top": [[n, round(v, 3)] for n, v in single[:8]]}
    # 4. Ablation: remove features the rule policy itself computes.
    keep = [i for i, n in enumerate(tp.FEATURES) if n not in DECISION_FEATURES]
    ab = fit_both(train, keep)
    xt_keep = x_test[:, keep]
    out["without_decision_features"] = {
        "removed": DECISION_FEATURES,
        "rf": scores(y_test, ab["rf"].predict(xt_keep)),
        "mlp": scores(y_test, ab["mlp"].predict(xt_keep)),
    }
    return out


def split_original(sessions: dict[str, list[dict]], names: list[str], n_rows: int) -> tuple[list[dict], list[dict]]:
    """Return the first ``n_rows`` labelled frames of the original files (what train_policy.py saw), and the rest."""
    rows = [r for s in names for r in sessions.get(s, [])]
    return rows[:n_rows], sorted(rows[n_rows:], key=lambda r: r["t"])


def split_by_time(rows: list[dict], frac: float, gap_s: float) -> tuple[list[dict], list[dict]]:
    """Earlier ``frac`` of the time span for training, the rest for evaluation, ``gap_s`` dropped between."""
    if not rows:
        return [], []
    t0, t1 = rows[0]["t"], rows[-1]["t"]
    cut = t0 + frac * (t1 - t0)
    return [r for r in rows if r["t"] < cut - gap_s / 2], [r for r in rows if r["t"] >= cut + gap_s / 2]


def both_scores(models: dict, rows: list[dict]) -> dict:
    """Score both models on ``rows``."""
    x, y = xy(rows)
    return {"rf": scores(y, models["rf"].predict(x)), "mlp": scores(y, models["mlp"].predict(x))}


def _line(name: str, s: dict) -> str:
    return (
        f"  {name:28s} rf acc {s['rf']['accuracy']:.3f} bal {s['rf']['balanced_accuracy']:.3f} F1 {s['rf']['macro_f1']:.3f}"
        f" | mlp acc {s['mlp']['accuracy']:.3f} bal {s['mlp']['balanced_accuracy']:.3f} F1 {s['mlp']['macro_f1']:.3f}"
    )


def main() -> None:
    """Compare RF and MLP on the original and later data and write the report and charts."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--logs", default="~/reachy_policy_logs")
    parser.add_argument("--original", nargs="+", default=ORIGINAL)
    parser.add_argument(
        "--original-rows",
        type=int,
        default=23897,
        help="Frames the random-forest baseline was trained and tested on (results/metrics.json)",
    )
    parser.add_argument("--later-train-frac", type=float, default=0.6)
    parser.add_argument("--out", default=str(Path(__file__).parent / "results" / "compare"))
    parser.add_argument("--skip-leakage", action="store_true")
    parser.add_argument("--seeds", type=int, default=5, help="MLP seeds for the spread on the base split")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sessions = load_sessions(args.logs)
    original, later = split_original(sessions, args.original, args.original_rows)
    later_train, later_eval = split_by_time(later, args.later_train_frac, gap_s=30.0)
    new_sessions = sorted(s for s in sessions if s not in args.original)

    def label_counts(rows):
        return dict(Counter(r["_label"] for r in rows))

    report: dict = {
        "features": tp.FEATURES,
        "n_features": len(tp.FEATURES),
        "classes": CLASSES,
        "sessions": {s: {"frames": len(v), "labels": label_counts(v)} for s, v in sessions.items()},
        "original": {"files": args.original, "frames": len(original), "labels": label_counts(original)},
        "later": {
            "frames": len(later),
            "train_frames": len(later_train),
            "eval_frames": len(later_eval),
            "train_labels": label_counts(later_train),
            "eval_labels": label_counts(later_eval),
        },
        "new_sessions": new_sessions,
        "bad_gaze_corrections": len(corrections(args.logs)),
    }

    # ---- base: exactly the random forest's data and temporal split.
    train, test = temporal_split(original)
    x_test, y_test = xy(test)
    base = fit_both(train)
    report["base"] = {
        "sizes": {**base["sizes"], "test": len(test)},
        "mlp_best_epoch": base["mlp"].best_epoch,
        "mlp_epochs_run": len(base["mlp"].history),
        "mlp_history": base["mlp"].history,
        "rf": {**scores(y_test, base["rf"].predict(x_test)), "latency": latency(base["rf"], x_test)},
        "mlp": {**scores(y_test, base["mlp"].predict(x_test)), "latency": latency(base["mlp"], x_test)},
    }
    fit, val = val_split(train)
    (x_fit, y_fit), (x_val, y_val) = xy(fit), xy(val)
    spread = []
    for seed in range(args.seeds):
        m = train_mlp(x_fit, y_fit, x_val, y_val, seed=seed)
        s = scores(y_test, m.predict(x_test))
        spread.append(
            {
                "seed": seed,
                "best_epoch": m.best_epoch,
                **{k: s[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")},
            }
        )
    report["base"]["mlp_seeds"] = spread
    print(f"base: {len(original)} frames; train {len(train)} (MLP fit {len(fit)} + val {len(val)}) / test {len(test)}")
    print(_line("original test blocks", {"rf": report["base"]["rf"], "mlp": report["base"]["mlp"]}))
    print("  MLP over seeds: bal " + ", ".join(f"{s['balanced_accuracy']:.3f}" for s in spread))
    print(
        f"  latency ms/frame: rf {report['base']['rf']['latency']['single_frame_ms_median']:.2f}"
        f"  mlp {report['base']['mlp']['latency']['single_frame_ms_median']:.3f}"
    )

    if not args.skip_leakage:
        report["leakage"] = leakage(original, train, test)
        print("leakage:", json.dumps({k: v for k, v in report["leakage"].items() if k != "without_decision_features"}))
        ab = report["leakage"]["without_decision_features"]
        print(_line("without decision features", ab))

    # ---- independent: the base models on data they never saw.
    report["independent"] = {"later_eval": both_scores(base, later_eval), "later_all": both_scores(base, later)}
    for s in new_sessions:
        report["independent"][s] = both_scores(base, sessions[s])
    print("independent (models trained on original data only):")
    for k, v in report["independent"].items():
        print(_line(k, v))

    # ---- expanded: add the earlier 60% of the later period to training; score on the reserved 40% and new sessions.
    expanded = fit_both(train + later_train)
    report["expanded"] = {
        "extra_train_frames": len(later_train),
        "sizes": expanded["sizes"],
        "original_test": both_scores(expanded, test),
        "later_eval": both_scores(expanded, later_eval),
    }
    for s in new_sessions:
        report["expanded"][s] = both_scores(expanded, sessions[s])
    print(f"expanded (+{len(later_train)} frames):")
    for k in ["original_test", "later_eval", *new_sessions]:
        print(_line(k, report["expanded"][k]))

    (out / "report.json").write_text(json.dumps(report, indent=2))
    import charts

    charts.render(report, out)
    print(f"Wrote {out / 'report.json'} and charts in {out}")


if __name__ == "__main__":
    main()
