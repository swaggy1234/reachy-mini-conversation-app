"""Learned social-attention policy with teacher-independent features: leakage study, RF / MLP / GRU, evaluation.

Offline only (reads ~/reachy_policy_logs; never talks to the robot or the running app).

Data
  * Development pool: every session except the held-out one(s). Today's session (--holdout) is never used for
    training, validation or model selection.
  * Session-aware grouped cross-validation inside the pool: frames are grouped into 60-s blocks per session; 5 folds
    of whole blocks, stratified so every behaviour is spread across folds (rare behaviours occur in only 3-6 blocks).
    Each fold's training blocks hold out one inner fold for validation/early stopping. Training frames within 10 s
    of a test or validation block are purged, so no training sequence (1.3 s) or 10-s history window overlaps
    evaluation frames. Every pool frame is predicted exactly once, by a model that never saw its block.

Usage (from the repo root):
  policy_training/.venv/bin/python policy_training/social_policy_experiment.py --holdout policy-20261208-153408
"""

from __future__ import annotations
import os
import copy
import glob
import json
import time
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import train_policy as tp
import compare_models as cm
import independent_features as indf


CLASSES = cm.CLASSES
BLOCK_S, FOLDS, PURGE_S = 60.0, 5, 10.0
SEQ_LEN = 24  # ~1.3 s at ~18 fps.
DECISION = {  # The 11 policy-derived features, grouped by what they are.
    "interaction_state (6)": [f"state_{s}" for s in tp.STATES],
    "primary_present": ["primary_present"],
    "speaker_present / speaker_in_view": ["speaker_present", "speaker_in_view"],
    "acquiring_face": ["acquiring_face"],
    "survey": ["survey"],
}
DECISION_FLAT = [f for group in DECISION.values() for f in group]
IDX31 = {name: i for i, name in enumerate(tp.FEATURES)}


# --------------------------------------------------------------------------------------------- data
def load(log_dir: str, holdout: list[str], snapshot_until: float | None, version: int = indf.FEATURE_VERSION) -> dict:
    """Load labelled feature rows per session, cutting holdout logs at ``snapshot_until``."""
    sessions: dict[str, dict] = {}
    for path in sorted(glob.glob(os.path.join(os.path.expanduser(log_dir), "policy-*.jsonl"))):
        sid = Path(path).stem
        stream, rows = indf.FeatureStream(version), defaultdict(list)
        start = None
        corrections = 0
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if sid in holdout and snapshot_until is not None and row.get("t", 0) > snapshot_until:
                    break
                if row.get("event"):
                    corrections += 1
                    continue
                vec = stream.push(row)  # Every frame feeds the history, labelled or not.
                label = tp.GROUPS.get(row.get("behaviour") or "")
                start = row["t"] if start is None else start
                if label not in CLASSES:
                    continue
                rows["t"].append(row["t"])
                rows["label"].append(label)
                rows["x"].append(vec)
                rows["x31"].append(tp.features(row))
                rows["block"].append(int((row["t"] - start) // BLOCK_S))
                rows["seg"].append(stream_seg(stream))
        if not rows["t"]:
            continue
        sessions[sid] = {k: np.array(v) for k, v in rows.items()} | {"corrections": corrections, "path": path}
    return sessions


def stream_seg(stream: indf.FeatureStream) -> int:
    """Segment id: changes whenever FeatureStream resets (a >10 s gap), so sequences never span a gap."""
    if not hasattr(stream, "_seg_marker") or stream._seg_marker is not stream.speech:
        stream._seg_marker = stream.speech
        stream._seg_id = getattr(stream, "_seg_id", -1) + 1
    return stream._seg_id


def cv_roles(sessions: dict, pool: list[str], fold: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Role per frame for one fold: 0 train, 1 val, 2 test, -1 purged."""
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.concatenate([sessions[sid]["label"] for sid in pool])
    groups = np.concatenate([[f"{sid}:{b}" for b in sessions[sid]["block"]] for sid in pool])
    outer = list(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(y, y, groups))
    role = np.zeros(len(y), int)
    rest, test = outer[fold]
    role[test] = 2
    inner = next(
        StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed + 1).split(y[rest], y[rest], groups[rest])
    )
    role[rest[inner[1]]] = 1
    roles, start = {}, 0
    for sid in pool:
        n = len(sessions[sid]["t"])
        r = role[start : start + n].copy()
        t = sessions[sid]["t"]
        held = t[r > 0]
        if len(held):
            nearest = np.minimum(
                np.abs(held[np.clip(np.searchsorted(held, t), 0, len(held) - 1)] - t),
                np.abs(held[np.clip(np.searchsorted(held, t) - 1, 0, len(held) - 1)] - t),
            )
            r[(r == 0) & (nearest <= PURGE_S)] = -1
        roles[sid] = r
        start += n
    return roles


def gather(
    sessions: dict, roles: dict, want: int, key: str = "x"
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, np.ndarray]]]:
    """Stack features and labels for frames with role ``want``, plus their session indices."""
    xs, ys, where = [], [], []
    for sid, role in roles.items():
        m = role == want
        if m.any():
            xs.append(sessions[sid][key][m])
            ys.append(sessions[sid]["label"][m])
            where.append((sid, np.flatnonzero(m)))
    return np.concatenate(xs), np.concatenate(ys), where


def lagged(s: dict, names: list[str], lag: float) -> np.ndarray:
    """Return the named 31-feature columns as they were ``lag`` seconds earlier (same session); zeros before the start."""
    cols = [IDX31[n] for n in names]
    out = np.zeros((len(s["t"]), len(cols)))
    t = s["t"]
    idx = np.searchsorted(t, t - lag, side="right") - 1
    ok = idx >= 0
    out[ok] = s["x31"][idx[ok]][:, cols]
    return out


# --------------------------------------------------------------------------------------------- metrics
def evaluate(y: np.ndarray, p: np.ndarray, t: np.ndarray | None = None, groups: np.ndarray | None = None) -> dict:
    """Return accuracy, balanced accuracy, macro F1, per-class and confusion metrics, plus stability if timed."""
    from sklearn.metrics import f1_score, recall_score, precision_score, confusion_matrix

    present = [c for c in CLASSES if c in set(y)]
    out = {
        "frames": int(len(y)),
        "accuracy": float(np.mean(y == p)),
        "balanced_accuracy": float(np.mean(recall_score(y, p, labels=present, average=None, zero_division=0)))
        if present
        else None,
        "macro_f1": float(f1_score(y, p, labels=present, average="macro", zero_division=0)) if present else None,
        "per_class": {
            c: {
                "precision": float(pr),
                "recall": float(rc),
                "support": int((y == c).sum()),
                "predicted": int((p == c).sum()),
            }
            for c, pr, rc in zip(
                present,
                precision_score(y, p, labels=present, average=None, zero_division=0),
                recall_score(y, p, labels=present, average=None, zero_division=0),
            )
        },
        "false_alarms": {c: int(((p == c) & (y != c)).sum()) for c in CLASSES if c not in present and (p == c).any()},
        "confusion": {"labels": CLASSES, "matrix": confusion_matrix(y, p, labels=CLASSES).tolist()},
    }
    if t is not None and groups is not None:
        out["stability"] = stability(y, p, t, groups)
    return out


def stability(y: np.ndarray, p: np.ndarray, t: np.ndarray, groups: np.ndarray) -> dict:
    """Behaviour switches per minute (model vs teacher) and the share of switches that revert within 0.5 s."""

    def runs(labels: np.ndarray, times: np.ndarray) -> tuple[int, int]:
        switches = flicker = 0
        start = 0
        for i in range(1, len(labels) + 1):
            if i == len(labels) or labels[i] != labels[start]:
                if i < len(labels):
                    switches += 1
                    if 0 < start and times[i - 1] - times[start] < 0.5 and labels[start - 1] == labels[i]:
                        flicker += 1
                start = i
        return switches, flicker

    minutes, ms, mf, ts = 0.0, 0, 0, 0
    for g in np.unique(groups):
        m = groups == g
        tt = t[m]
        order = np.argsort(tt)
        tt = tt[order]
        if len(tt) < 2:
            continue
        minutes += (tt[-1] - tt[0]) / 60.0
        s, f = runs(p[m][order], tt)
        ms, mf = ms + s, mf + f
        ts += runs(y[m][order], tt)[0]
    minutes = max(minutes, 1e-9)
    return {
        "minutes": minutes,
        "model_switches_per_min": ms / minutes,
        "teacher_switches_per_min": ts / minutes,
        "model_flickers_per_min": mf / minutes,
    }


def lat_single(fn, x: np.ndarray, n: int = 300) -> float:
    """Return the median single-frame latency of ``fn`` in milliseconds."""
    fn(x[:1])
    times = []
    for i in range(min(n, len(x))):
        a = time.perf_counter()
        fn(x[i : i + 1])
        times.append((time.perf_counter() - a) * 1e3)
    return float(np.median(times))


# --------------------------------------------------------------------------------------------- GRU
class SeqData:
    """Index windows: for frame i, the previous SEQ_LEN frames of the same session segment (left-padded)."""

    def __init__(self, sessions: dict, roles: dict | None, want: int | None, sids: list[str] | None = None) -> None:
        """Collect the frame indices to window for each session and role."""
        self.parts = []
        for sid in sids if sids is not None else list(roles):
            s = sessions[sid]
            m = np.ones(len(s["t"]), bool) if roles is None else roles[sid] == want
            if m.any():
                self.parts.append((sid, np.flatnonzero(m)))
        self.sessions = sessions

    def windows(self, scaler) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return scaled left-padded windows with labels, times and block groups."""
        xs, ys, ts, gs = [], [], [], []
        for sid, idx in self.parts:
            s = self.sessions[sid]
            x = scaler.transform(s["x"]).astype(np.float32)
            seg = s["seg"]
            # Start of each frame's segment.
            seg_start = np.zeros(len(seg), int)
            for i in range(1, len(seg)):
                seg_start[i] = seg_start[i - 1] if seg[i] == seg[i - 1] else i
            offs = np.arange(-SEQ_LEN + 1, 1)
            w = idx[:, None] + offs[None, :]
            w = np.maximum(w, seg_start[idx][:, None])
            xs.append(x[w])
            ys.append(s["label"][idx])
            ts.append(s["t"][idx])
            gs.append(np.array([f"{sid}:{b}" for b in s["block"][idx]]))
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(ts), np.concatenate(gs)


def train_gru(xtr, ytr, xva, yva, seed: int = 0):
    """Train the class-weighted GRU(32), early-stopped on validation macro F1, and wrap it for prediction."""
    import torch
    from sklearn.metrics import f1_score

    torch.manual_seed(seed)
    torch.set_num_threads(2)  # The live app shares this Mac.
    classes = sorted(set(ytr))
    ci = {c: i for i, c in enumerate(classes)}
    yt = torch.tensor([ci[c] for c in ytr])
    counts = np.bincount(yt.numpy(), minlength=len(classes))
    weight = torch.tensor(len(yt) / (len(classes) * np.maximum(counts, 1)), dtype=torch.float32)

    class Net(torch.nn.Module):
        def __init__(self, d: int, k: int) -> None:
            super().__init__()
            self.gru = torch.nn.GRU(d, 32, batch_first=True)
            self.head = torch.nn.Linear(32, k)

        def forward(self, x):
            out, _ = self.gru(x)
            return self.head(out[:, -1])

    net = Net(xtr.shape[2], len(classes))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = torch.nn.CrossEntropyLoss(weight=weight)
    xt, xv = torch.from_numpy(xtr), torch.from_numpy(xva)
    val_classes = [c for c in classes if c in set(yva)]
    best, best_f1, best_epoch, wait, hist = None, -1.0, 0, 0, []
    rng = np.random.default_rng(seed)
    for epoch in range(1, 41):
        net.train()
        order = rng.permutation(len(xt))
        total = 0.0
        for i in range(0, len(order), 256):
            b = order[i : i + 256]
            opt.zero_grad()
            loss = lossf(net(xt[b]), yt[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            pv = np.concatenate([net(xv[i : i + 2048]).argmax(1).numpy() for i in range(0, len(xv), 2048)])
        f1 = f1_score(yva, np.array(classes)[pv], labels=val_classes, average="macro", zero_division=0)
        hist.append({"epoch": epoch, "train_loss": total / len(xt), "val_macro_f1": float(f1)})
        if f1 > best_f1 + 1e-4:
            best, best_f1, best_epoch, wait = copy.deepcopy(net.state_dict()), f1, epoch, 0
        else:
            wait += 1
            if wait >= 8 and epoch >= 5:
                break
    net.load_state_dict(best)
    net.eval()

    class Wrapped:
        def __init__(self):
            self.net, self.classes, self.history, self.best_epoch = net, np.array(classes), hist, best_epoch

        def predict(self, x: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                xx = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
                return self.classes[
                    np.concatenate([self.net(xx[i : i + 2048]).argmax(1).numpy() for i in range(0, len(xx), 2048)])
                ]

    return Wrapped()


# --------------------------------------------------------------------------------------------- leakage study
def entropy(labels) -> float:
    """Return the Shannon entropy of ``labels`` in bits."""
    c = np.array(list(Counter(labels).values()), float)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def nmi(feature: np.ndarray, labels: np.ndarray) -> float:
    """I(label; feature) / H(label) for a discrete (or binned) feature."""
    h = entropy(labels)
    cond = 0.0
    for v in np.unique(feature):
        m = feature == v
        cond += m.mean() * entropy(labels[m])
    return (h - cond) / h if h > 0 else 0.0


def _stack(sessions: dict, roles: dict, want: int, extra_fn=None, key: str = "x"):
    xs, ys = [], []
    for sid, role in roles.items():
        m = role == want
        if not m.any():
            continue
        s = sessions[sid]
        x = s[key][m]
        if extra_fn is not None:
            x = np.hstack([x, extra_fn(s)[m]])
        xs.append(x)
        ys.append(s["label"][m])
    return np.concatenate(xs), np.concatenate(ys)


def _rf_fast(x, y):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        n_estimators=100, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=2
    ).fit(x, y)


def leakage_study(sessions: dict, folds: list[dict], out: dict) -> None:
    """Out-of-fold random forest (100 trees) with the teacher's features added now or from the past."""
    from sklearn.metrics import f1_score, balanced_accuracy_score

    def score(extra_fn) -> dict:
        ys, ps = [], []
        for roles in folds:
            model = _rf_fast(*_stack(sessions, roles, 0, extra_fn))
            x, y = _stack(sessions, roles, 2, extra_fn)
            ys.append(y)
            ps.append(model.predict(x))
        y, p = np.concatenate(ys), np.concatenate(ps)
        present = [c for c in CLASSES if c in set(y)]
        rec = {c: float(np.mean(p[y == c] == c)) for c in present}
        return {
            "balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, labels=present, average="macro", zero_division=0)),
            "recall": rec,
        }

    def cur(names):
        return lambda s: s["x31"][:, [IDX31[n] for n in names]]

    def lag(names, sec):
        return lambda s: lagged(s, names, sec)

    study = {
        "independent only": score(None),
        "+ all 11, same frame": score(cur(DECISION_FLAT)),
        "+ all 11, 1 s earlier": score(lag(DECISION_FLAT, 1.0)),
        "+ all 11, 5 s earlier": score(lag(DECISION_FLAT, 5.0)),
    }
    print("  leakage ablation:", {k: round(v["balanced_accuracy"], 3) for k, v in study.items()}, flush=True)
    per_group = {
        group: {"same_frame": score(cur(names)), "lag_5s": score(lag(names, 5.0))} for group, names in DECISION.items()
    }
    info = {}
    pool = list(folds[0])
    y = np.concatenate([sessions[sid]["label"] for sid in pool])
    for group, names in DECISION.items():

        def enc(a):  # Joint value of a binary group.
            return (a * (2 ** np.arange(a.shape[1]))).sum(1)

        now = np.concatenate([enc(sessions[sid]["x31"][:, [IDX31[n] for n in names]]) for sid in pool])
        ago = np.concatenate([enc(lagged(sessions[sid], names, 5.0)) for sid in pool])
        info[group] = {"nmi_same_frame": nmi(now, y), "nmi_5s_earlier": nmi(ago, y)}
    table = defaultdict(Counter)
    for sid in pool:
        st = sessions[sid]["x31"][:, [IDX31[f"state_{x}"] for x in tp.STATES]]
        for k, lab in zip(st.argmax(1) + (st.max(1) == 0) * 99, sessions[sid]["label"]):
            table["none" if k >= 99 else tp.STATES[k]][lab] += 1
    out["leakage"] = {
        "ablation": study,
        "per_group": per_group,
        "information": info,
        "state_to_label": {k: dict(v) for k, v in table.items()},
    }


def fit_all(sessions: dict, roles: dict):
    """RF (train+val), MLP and GRU (early-stopped on val), RF on the teacher's 31, RF without robot motion."""
    from sklearn.preprocessing import StandardScaler

    x_tr, y_tr = _stack(sessions, roles, 0)
    x_va, y_va = _stack(sessions, roles, 1)
    x31 = np.vstack([_stack(sessions, roles, 0, key="x31")[0], _stack(sessions, roles, 1, key="x31")[0]])
    keep = [i for i, n in enumerate(indf.FEATURES) if n not in indf.ROBOT_MOTION]
    both_x, both_y = np.vstack([x_tr, x_va]), np.concatenate([y_tr, y_va])
    scaler = StandardScaler().fit(x_tr)
    seq_tr = SeqData(sessions, roles, 0).windows(scaler)
    seq_va = SeqData(sessions, roles, 1).windows(scaler)
    return {
        "Random forest": cm.train_rf(both_x, both_y),
        "MLP (64-32)": cm.train_mlp(x_tr, y_tr, x_va, y_va),
        "GRU (32)": train_gru(seq_tr[0], seq_tr[1], seq_va[0], seq_va[1]),
        "Random forest (teacher's 31)": cm.train_rf(x31, both_y),
        "Random forest, no robot-motion features": cm.train_rf(both_x[:, keep], both_y),
        "_scaler": scaler,
        "_keep": keep,
    }


def predict_all(
    models: dict, sessions: dict, roles: dict | None, want: int | None, sids: list[str] | None = None
) -> dict:
    """Predictions of every model on the chosen frames, plus labels, times and stability groups."""
    parts = SeqData(sessions, roles, want, sids).parts
    x = np.concatenate([sessions[sid]["x"][idx] for sid, idx in parts])
    x31 = np.concatenate([sessions[sid]["x31"][idx] for sid, idx in parts])
    seq = SeqData(sessions, roles, want, sids).windows(models["_scaler"])
    return {
        "y": seq[1],
        "t": seq[2],
        "g": seq[3],
        "Random forest": models["Random forest"].predict(x),
        "MLP (64-32)": models["MLP (64-32)"].predict(x),
        "GRU (32)": models["GRU (32)"].predict(seq[0]),
        "Random forest (teacher's 31)": models["Random forest (teacher's 31)"].predict(x31),
        "Random forest, no robot-motion features": models["Random forest, no robot-motion features"].predict(
            x[:, models["_keep"]]
        ),
    }


MODEL_NAMES = [
    "Random forest (teacher's 31)",
    "Random forest",
    "MLP (64-32)",
    "GRU (32)",
    "Random forest, no robot-motion features",
]


def main() -> None:
    """Run the social-policy experiment: cross-validate, test on holdout, save models, report and charts."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--logs", default="~/reachy_policy_logs")
    parser.add_argument("--holdout", nargs="+", required=True)
    parser.add_argument(
        "--snapshot-until",
        type=float,
        default=None,
        help="Unix time: read the (growing) holdout log only up to here (default: now)",
    )
    parser.add_argument("--out", default=str(Path(__file__).parent / "results" / "social"))
    parser.add_argument("--models", default=str(Path(__file__).parent / "models"))
    parser.add_argument("--skip-leakage", action="store_true")
    parser.add_argument("--feature-version", type=int, default=indf.FEATURE_VERSION)
    args = parser.parse_args()
    out_dir, model_dir = Path(args.out), Path(args.models)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    snapshot = args.snapshot_until or time.time()

    t0 = time.perf_counter()
    sessions = load(args.logs, args.holdout, snapshot, args.feature_version)
    pool = [s for s in sessions if s not in args.holdout]
    holdout = [s for s in args.holdout if s in sessions]
    folds = [cv_roles(sessions, pool, k) for k in range(FOLDS)]
    report: dict = {
        "snapshot_until": snapshot,
        "feature_version": args.feature_version,
        "features": indf.FEATURES,
        "n_features": len(indf.FEATURES),
        "excluded_teacher_fields": [
            "interaction_state",
            "primary_track",
            "speaker_track",
            "survey",
            "acquiring_face",
            "offscreen",
            "n_remembered",
        ],
        "split": {"block_s": BLOCK_S, "folds": FOLDS, "purge_s": PURGE_S, "seq_len": SEQ_LEN},
        "sessions": {
            sid: {
                "frames": int(len(s["t"])),
                "labels": dict(Counter(s["label"])),
                "bad_gaze": s["corrections"],
                "role": "holdout" if sid in holdout else "pool",
            }
            for sid, s in sessions.items()
        },
        "folds": [
            {
                "test": dict(Counter(_stack(sessions, f, 2)[1])),
                "train_frames": int(sum((r == 0).sum() for r in f.values())),
                "val_frames": int(sum((r == 1).sum() for r in f.values())),
                "purged_frames": int(sum((r == -1).sum() for r in f.values())),
            }
            for f in folds
        ],
    }
    print(
        f"loaded {sum(len(s['t']) for s in sessions.values()):,} labelled frames in {time.perf_counter() - t0:.0f} s"
    )
    for k, f in enumerate(report["folds"]):
        print(
            f"  fold {k}: train {f['train_frames']:,} val {f['val_frames']:,} purged {f['purged_frames']:,} test {f['test']}"
        )

    if not args.skip_leakage:
        leakage_study(sessions, folds, report)

    # Out-of-fold predictions for every pool frame.
    oof: dict[str, list] = defaultdict(list)
    report["training"] = {"folds": []}
    for k, roles in enumerate(folds):
        models = fit_all(sessions, roles)
        pred = predict_all(models, sessions, roles, 2)
        for key, value in pred.items():
            oof[key].append(value)
        report["training"]["folds"].append(
            {
                "mlp_best_epoch": models["MLP (64-32)"].best_epoch,
                "gru_best_epoch": models["GRU (32)"].best_epoch,
                "gru_history": models["GRU (32)"].history,
            }
        )
        print(
            f"  fold {k}: MLP epoch {models['MLP (64-32)'].best_epoch}, GRU epoch {models['GRU (32)'].best_epoch}",
            flush=True,
        )
    oof = {k: np.concatenate(v) for k, v in oof.items()}
    results = {"pool_cv": {m: evaluate(oof["y"], oof[m], oof["t"], oof["g"]) for m in MODEL_NAMES}, "holdout": {}}

    # Final models on the whole pool (one inner fold kept for early stopping), scored on today's held-out session.
    final_roles = {sid: np.where(r == 2, 0, r) for sid, r in folds[0].items()}  # Fold 0's val stays val.
    final = fit_all(sessions, final_roles)
    for sid in holdout:
        pred = predict_all(final, sessions, None, None, [sid])
        results["holdout"][sid] = {m: evaluate(pred["y"], pred[m], pred["t"], pred["g"]) for m in MODEL_NAMES}
    report["results"] = results
    report["training"]["final"] = {
        "mlp_best_epoch": final["MLP (64-32)"].best_epoch,
        "gru_best_epoch": final["GRU (32)"].best_epoch,
        "gru_history": final["GRU (32)"].history,
        "mlp_history": final["MLP (64-32)"].history,
    }

    # Latency: feature extraction per frame (FeatureStream.push) + one model call per frame.
    rows = []
    with open(sessions[pool[-1]]["path"], encoding="utf-8") as fh:
        for line in fh:
            if len(rows) >= 2000:
                break
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not r.get("event"):
                rows.append(r)
    fs = indf.FeatureStream(args.feature_version)
    a = time.perf_counter()
    for r in rows:
        fs.push(r)
    feat_ms = (time.perf_counter() - a) * 1e3 / len(rows)
    import torch

    torch.set_num_threads(1)
    for name in ("Random forest", "Random forest (teacher's 31)"):
        final[name].set_params(n_jobs=1)
    xs = np.concatenate([sessions[sid]["x"] for sid in pool])[:2000]
    x31s = np.concatenate([sessions[sid]["x31"] for sid in pool])[:2000]
    seqs = SeqData(sessions, None, None, pool[:1]).windows(final["_scaler"])[0][:2000]
    report["latency_ms"] = {
        "feature_extraction": feat_ms,
        "Random forest": lat_single(final["Random forest"].predict, xs),
        "MLP (64-32)": lat_single(final["MLP (64-32)"].predict, xs),
        "GRU (32)": lat_single(final["GRU (32)"].predict, seqs),
        "Random forest (teacher's 31)": lat_single(final["Random forest (teacher's 31)"].predict, x31s),
    }
    final["Random forest"].set_params(n_jobs=2)

    import joblib

    joblib.dump(
        {
            "model": final["Random forest"],
            "features": indf.FEATURES,
            "feature_version": args.feature_version,
            "kind": "rf",
        },
        model_dir / "rf_independent.joblib",
    )
    joblib.dump(
        {
            "model": final["MLP (64-32)"],
            "features": indf.FEATURES,
            "feature_version": args.feature_version,
            "kind": "mlp",
        },
        model_dir / "mlp_independent.joblib",
    )
    gru, scaler = final["GRU (32)"], final["_scaler"]
    torch.save(
        {
            "state_dict": gru.net.state_dict(),
            "classes": list(gru.classes),
            "seq_len": SEQ_LEN,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "features": indf.FEATURES,
            "feature_version": args.feature_version,
            "input_dim": len(indf.FEATURES),
        },
        model_dir / "gru_independent.pt",
    )

    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float))
    print_summary(report)
    import social_charts

    social_charts.render(report, out_dir)
    print(f"Wrote {out_dir / 'report.json'}, charts in {out_dir}, models in {model_dir}")


def print_summary(report: dict) -> None:
    """Print accuracy, F1 and switch rates per model and split, plus latency."""
    for where, res in (
        ("pool, out-of-fold", report["results"]["pool_cv"]),
        *((f"holdout {k}", v) for k, v in report["results"]["holdout"].items()),
    ):
        print(where)
        for name, r in res.items():
            st = r.get("stability", {})
            print(
                f"  {name:42s} acc {r['accuracy']:.3f} bal {r['balanced_accuracy']:.3f} F1 {r['macro_f1']:.3f}"
                f"  switches/min {st.get('model_switches_per_min', float('nan')):.1f}"
                f" (teacher {st.get('teacher_switches_per_min', float('nan')):.1f})"
            )
    print("latency ms:", {k: round(v, 3) for k, v in report["latency_ms"].items()})


if __name__ == "__main__":
    main()
