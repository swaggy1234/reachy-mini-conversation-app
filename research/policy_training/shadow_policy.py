"""Read-only shadow of the learned social-attention policy next to the running app.

It tails the policy log the app already writes (``REACHY_MINI_POLICY_LOG=1``), computes the teacher-independent
features with the same ``FeatureStream`` used in training, predicts a behaviour with the saved models, and compares
each prediction with what the rule policy actually chose.

It cannot move the robot: it imports no robot SDK, opens no network connection and only reads the log file.
Predictions go to ``policy_training/shadow/<session>.jsonl``; a rolling summary prints every few seconds, and an
atomic status file (``~/reachy_policy_logs/neural_status.json``) feeds the dashboard's read-only Neural Attention
panel. Each frame also records what the hybrid arbiter (``arbiter.py``) *would* choose; it is never applied.

Usage (from the repo root, while the app runs):
  policy_training/.venv/bin/python policy_training/shadow_policy.py            # follow the newest log
  policy_training/.venv/bin/python policy_training/shadow_policy.py --once     # replay what exists, then exit
"""

from __future__ import annotations
import os
import glob
import json
import time
import argparse
from pathlib import Path
from collections import Counter, deque

import numpy as np
import arbiter as arb
import train_policy as tp
import independent_features as indf


HERE = Path(__file__).parent


def load_models(model_dir: Path) -> dict:
    """Load the RF, MLP and GRU models found in ``model_dir``, checking they share one feature version."""
    import joblib

    models = {}
    versions = set()
    for name, file in (("rf", "rf_independent.joblib"), ("mlp", "mlp_independent.joblib")):
        path = model_dir / file
        if path.exists():
            bundle = joblib.load(path)
            if bundle["features"] != indf.FEATURES:
                raise SystemExit(f"{file} was trained on different features; retrain first")
            versions.add(bundle.get("feature_version", 1))
            model = bundle["model"]
            if hasattr(model, "n_jobs"):
                model.set_params(n_jobs=1)
            models[name] = model
    gru_path = model_dir / "gru_independent.pt"
    if gru_path.exists():
        import torch

        torch.set_num_threads(1)
        saved = torch.load(gru_path, weights_only=False)

        class Net(torch.nn.Module):
            def __init__(self, d: int, k: int) -> None:
                super().__init__()
                self.gru = torch.nn.GRU(d, 32, batch_first=True)
                self.head = torch.nn.Linear(32, k)

            def forward(self, x):
                out, _ = self.gru(x)
                return self.head(out[:, -1])

        versions.add(saved.get("feature_version", 1))
        net = Net(saved["input_dim"], len(saved["classes"]))
        net.load_state_dict(saved["state_dict"])
        net.eval()
        models["gru"] = {
            "net": net,
            "classes": np.array(saved["classes"]),
            "seq_len": saved["seq_len"],
            "mean": np.array(saved["scaler_mean"]),
            "scale": np.array(saved["scaler_scale"]),
            "temperature": float(saved.get("temperature", 1.0)),
        }
    if not models:
        raise SystemExit(f"No models in {model_dir}; run social_policy_experiment.py first")
    if len(versions) != 1:
        raise SystemExit(f"Models in {model_dir} mix feature versions {sorted(versions)}; retrain or archive")
    models["_feature_version"] = versions.pop()
    return models


def write_status(path: Path, status: dict) -> None:
    """Atomic write so the dashboard never reads half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, default=float))
    os.replace(tmp, path)


class Shadow:
    """Run the trained models read-only alongside the rule policy on a live log."""

    def __init__(self, log: Path, models: dict, out_dir: Path, window_s: float, status: Path | None = None) -> None:
        """Open the shadow output log and set up the feature stream, arbiter and agreement counters."""
        self.feature_version = models.pop("_feature_version", indf.FEATURE_VERSION)
        self.log, self.models, self.window_s, self.status = log, models, window_s, status
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out = (out_dir / f"{log.stem}.jsonl").open("a", encoding="utf-8")
        self.stream = indf.FeatureStream(version=self.feature_version)
        self.arbiter = arb.Arbiter()
        self.last: dict = {}
        self.offset = 0
        self.seq: deque = deque(maxlen=models["gru"]["seq_len"] if "gru" in models else 1)
        self.recent: deque = deque()  # (t, teacher, {model: prediction})
        self.total = Counter()
        self.agree = Counter()
        self.ms = Counter()

    def predict(self, x: list[float]) -> dict[str, tuple[str, float]]:
        """(label, confidence) per model; confidence is the top class probability (GRU: temperature-scaled)."""
        out = {}
        row = np.array([x])
        for name in ("rf", "mlp"):
            if name in self.models:
                a = time.perf_counter()
                proba = self.models[name].predict_proba(row)[0]
                k = int(proba.argmax())
                self.ms[name] += (time.perf_counter() - a) * 1e3
                out[name] = (str(self.models[name].classes_[k]), float(proba[k]))
        if "gru" in self.models:
            import torch

            g = self.models["gru"]
            self.seq.append((np.array(x) - g["mean"]) / np.where(g["scale"] == 0, 1, g["scale"]))
            seq = list(self.seq)
            seq = [seq[0]] * (g["seq_len"] - len(seq)) + seq  # Left-pad like training.
            a = time.perf_counter()
            with torch.no_grad():
                raw = g["net"](torch.tensor(np.array([seq]), dtype=torch.float32))[0]
                self.gru_logits = raw.numpy()  # For offline temperature calibration (replay_validate.py).
                proba = torch.softmax(raw / g["temperature"], 0).numpy()
            self.ms["gru"] += (time.perf_counter() - a) * 1e3
            k = int(proba.argmax())
            out["gru"] = (str(g["classes"][k]), float(proba[k]))
        return out

    def poll(self) -> int:
        """Score newly completed log lines, write shadow predictions and update agreement counts."""
        with self.log.open(encoding="utf-8") as handle:
            handle.seek(self.offset)
            chunk = handle.read()
        complete, _, _ = chunk.rpartition("\n")
        if not complete:
            return 0
        self.offset += len(complete.encode("utf-8")) + 1
        n = 0
        for line in complete.split("\n"):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("event"):
                self.out.write(
                    json.dumps(
                        {
                            "t": row.get("t"),
                            "event": row["event"],
                            "note": row.get("note"),
                            "desired": row.get("desired"),
                        }
                    )
                    + "\n"
                )
                continue
            prev = self.stream.prev_t
            x = self.stream.push(row)
            if prev is not None and row["t"] - prev > 10.0:
                self.seq.clear()
            teacher = tp.GROUPS.get(row.get("behaviour") or "")
            scored = self.predict(x)
            preds = {k: v[0] for k, v in scored.items()}
            would = self.arbiter.decide(row["t"], teacher, scored, row)
            self.out.write(
                json.dumps(
                    {
                        "t": row["t"],
                        "teacher": teacher,
                        "shadow": preds,
                        "confidence": {k: round(v[1], 4) for k, v in scored.items()},
                        "hybrid_would": would,
                        "applied": False,
                    }
                )
                + "\n"
            )
            self.last = {"t": row["t"], "rule": teacher, "scored": scored, "arbiter": would}
            if teacher is None:
                continue
            n += 1
            self.recent.append((row["t"], teacher, preds))
            for name, p in preds.items():
                self.total[name] += 1
                self.agree[name] += p == teacher
        self.out.flush()
        if self.recent:
            last = self.recent[-1][0]
            while self.recent and last - self.recent[0][0] > self.window_s:
                self.recent.popleft()
        return n

    def write_status(self) -> None:
        """Write the latest predictions and rolling agreement to the dashboard status file."""
        if self.status is None or not self.last:
            return
        models = {}
        for name, (label, conf) in self.last["scored"].items():
            rec = [(te, p[name]) for _, te, p in self.recent]
            models[name] = {
                "label": label,
                "confidence": conf,
                "agrees": label == self.last["rule"],
                "agreement": sum(te == p for te, p in rec) / max(1, len(rec)),
                "ms": self.ms[name] / max(1, self.total[name]),
            }
        write_status(
            self.status,
            {
                "written_at": time.time(),
                "frame_t": self.last["t"],
                "log": self.log.name,
                "feature_version": self.feature_version,
                "rule": self.last["rule"],
                "models": models,
                "arbiter": self.last["arbiter"],
                "arbiter_counts": self.arbiter.stats,
                "applied": False,
                "window_s": self.window_s,
            },
        )

    def report(self) -> str:
        """Return a text summary of shadow agreement, disagreements and arbiter use."""
        lines = [f"shadow of {self.log.name} (features v{self.feature_version}): read-only, never commands motors"]
        for name in self.total:
            rec = [(te, p[name]) for _, te, p in self.recent]
            roll = sum(te == p for te, p in rec) / max(1, len(rec))
            lines.append(
                f"  {name:4s} agrees with the rules {self.agree[name] / self.total[name]:6.1%} overall, "
                f"{roll:6.1%} last {self.window_s:.0f} s   ({self.ms[name] / self.total[name]:.2f} ms/frame)"
            )
        if self.recent:
            t, teacher, preds = self.recent[-1]
            lines.append(f"  now: rules → {teacher};  shadow → " + ", ".join(f"{k}: {v}" for k, v in preds.items()))
            disagree = Counter(
                (te, p.get("rf", p.get("gru"))) for _, te, p in self.recent if p.get("rf", p.get("gru")) != te
            )
            if disagree:
                lines.append(
                    "  disagreements in window: "
                    + "; ".join(f"rules {a} vs shadow {b} ×{n}" for (a, b), n in disagree.most_common(3))
                )
        if self.arbiter.stats:
            n = sum(self.arbiter.stats.values())
            lines.append(
                f"  hybrid would use the learned label {self.arbiter.stats.get('learned', 0) / n:.1%} of frames "
                f"(simulation only; not applied)"
            )
        return "\n".join(lines)


def main() -> None:
    """Shadow the newest (or given) policy log and print progress until stopped."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--logs", default="~/reachy_policy_logs")
    parser.add_argument("--file")
    parser.add_argument("--models", default=str(HERE / "models"))
    parser.add_argument("--out", default=str(HERE / "shadow"))
    parser.add_argument("--every", type=float, default=3.0)
    parser.add_argument("--window", type=float, default=60.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument(
        "--status",
        default=os.path.expanduser("~/reachy_policy_logs/neural_status.json"),
        help="dashboard status file (read-only panel); '' to disable",
    )
    args = parser.parse_args()
    files = sorted(glob.glob(os.path.join(os.path.expanduser(args.logs), "policy-*.jsonl")))
    log = Path(args.file) if args.file else Path(files[-1])
    shadow = Shadow(
        log, load_models(Path(args.models)), Path(args.out), args.window, Path(args.status) if args.status else None
    )
    while True:
        shadow.poll()
        shadow.write_status()
        print(("" if args.once else "\033[2J\033[H") + shadow.report(), flush=True)
        if args.once:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
