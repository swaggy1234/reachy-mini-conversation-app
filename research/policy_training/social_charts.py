"""Presentation charts for social_policy_experiment.py (static PNGs, light surface)."""

from __future__ import annotations
from pathlib import Path

import numpy as np
from charts import TEXT, TEXT2, _style, _grouped_h


MODELS = ["Random forest", "MLP (64-32)", "GRU (32)"]
REF = "Random forest (teacher's 31)"
COLORS = {
    "Random forest": "#257de0",
    "MLP (64-32)": "#f47230",
    "GRU (32)": "#00b894",
    REF: "#9c9c9c",
    "Teacher (rules)": "#6a4ce2",
}


def _pct(ax, lim=1.12):
    import matplotlib

    ax.set_xlim(0, lim)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))


def render(report: dict, out: Path) -> None:
    """Write the social-policy experiment charts for ``report`` into ``out``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    pool = report["results"]["pool_cv"]
    leak = report.get("leakage")  # Absent when run with --skip-leakage.
    if leak is not None:
        # 1. Leakage: what the 11 teacher features add, now vs from the past.
        ab = leak["ablation"]
        names = list(ab)
        fig, ax = plt.subplots(figsize=(8, 3), dpi=160)
        _grouped_h(
            ax,
            names,
            {
                "Balanced accuracy": [ab[n]["balanced_accuracy"] for n in names],
                "Macro F1": [ab[n]["macro_f1"] for n in names],
            },
            {"Balanced accuracy": "#257de0", "Macro F1": "#f47230"},
        )
        _pct(ax)
        ax.set_title(
            "Random forest on independent features, with the teacher's 11 features added",
            loc="left",
            fontsize=10,
            color=TEXT,
        )
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        _style(ax)
        fig.tight_layout()
        fig.savefig(out / "1_leakage_lag_test.png")
        plt.close(fig)

        # 2. Per-group: added balanced accuracy, same frame vs 5 s earlier.
        pg = leak["per_group"]
        base = ab["independent only"]["balanced_accuracy"]
        groups = list(pg)
        fig, ax = plt.subplots(figsize=(8, 3.2), dpi=160)
        y = np.arange(len(groups))[::-1]
        for i, (key, label, color) in enumerate(
            (("same_frame", "Same frame", "#257de0"), ("lag_5s", "5 s earlier", "#f47230"))
        ):
            vals = [(pg[g][key]["balanced_accuracy"] - base) * 100 for g in groups]
            ax.barh(y + 0.2 - 0.4 * i, vals, height=0.38, color=color, label=label, edgecolor="white")
            for yy, v in zip(y + 0.2 - 0.4 * i, vals):
                ax.text(
                    v + (0.15 if v >= 0 else -0.15),
                    yy,
                    f"{v:+.1f} pts",
                    va="center",
                    fontsize=8,
                    color=TEXT,
                    ha="left" if v >= 0 else "right",
                )
        ax.axvline(0, color="#bdbdbd", linewidth=1)
        ax.set_yticks(y, groups, fontsize=9, color=TEXT)
        ax.set_xlabel(
            "Change in balanced accuracy vs independent features only (percentage points)", fontsize=9, color=TEXT2
        )
        ax.set_title("Which teacher features carry the answer?", loc="left", fontsize=11, color=TEXT)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        _style(ax)
        lo = min(0, min(pg[g][k]["balanced_accuracy"] - base for g in groups for k in ("same_frame", "lag_5s"))) * 100
        hi = max(pg[g][k]["balanced_accuracy"] - base for g in groups for k in ("same_frame", "lag_5s")) * 100
        ax.set_xlim(min(lo - 1.5, -3), max(hi + 2.5, 5))
        fig.tight_layout()
        fig.savefig(out / "2_leakage_per_group.png")
        plt.close(fig)

    # 3. Headline comparison on the pool test blocks.
    order = [REF, *MODELS]
    fig, ax = plt.subplots(figsize=(8.5, 3.6), dpi=160)
    metrics = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro F1")]
    _grouped_h(
        ax,
        [m[1] for m in metrics],
        {m: [pool[m][k] for k, _ in metrics] for m in order},
        {m: COLORS[m] for m in order},
    )
    _pct(ax)
    ax.set_title(
        f"5-fold grouped CV, every pool frame tested once ({pool['Random forest']['frames']:,} frames)",
        loc="left",
        fontsize=10,
        color=TEXT,
    )
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "3_model_comparison.png")
    plt.close(fig)

    # 4. Per-class precision and recall for the three independent models.
    classes = list(pool["Random forest"]["per_class"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160, sharey=True)
    for ax, metric in zip(axes, ("precision", "recall")):
        _grouped_h(
            ax,
            [f"{c} (n={pool['Random forest']['per_class'][c]['support']})" for c in classes],
            {m: [pool[m]["per_class"][c][metric] for c in classes] for m in MODELS},
            {m: COLORS[m] for m in MODELS},
        )
        _pct(ax, 1.18)
        ax.set_title(metric.capitalize(), loc="left", fontsize=10, color=TEXT)
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="lower center", ncol=3)
    fig.suptitle(
        "Per-behaviour precision and recall, independent features (5-fold out-of-fold)",
        fontsize=11,
        color=TEXT,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "4_per_class_precision_recall.png")
    plt.close(fig)

    # 5. Stability.
    st = {m: pool[m]["stability"] for m in order}
    names = ["Teacher (rules)", *order]
    vals = [st["Random forest"]["teacher_switches_per_min"]] + [st[m]["model_switches_per_min"] for m in order]
    fig, ax = plt.subplots(figsize=(8, 2.9), dpi=160)
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, height=0.6, color=[COLORS[n] for n in names], edgecolor="white")
    for yy, v, n in zip(y, vals, names):
        flick = "" if n == "Teacher (rules)" else f"   ({st[n]['model_flickers_per_min']:.1f}/min revert within 0.5 s)"
        ax.text(v + max(vals) * 0.01, yy, f"{v:.1f}{flick}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, names, fontsize=9, color=TEXT)
    ax.set_xlim(0, max(vals) * 1.6)
    ax.set_xlabel("Behaviour switches per minute (lower = steadier)", fontsize=9, color=TEXT2)
    ax.set_title("Prediction stability (5-fold out-of-fold)", loc="left", fontsize=11, color=TEXT)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "5_stability.png")
    plt.close(fig)

    # 6. Latency.
    lat = report["latency_ms"]
    names = order
    vals = [lat[m] for m in names]
    fig, ax = plt.subplots(figsize=(8, 2.6), dpi=160)
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, height=0.55, color=[COLORS[n] for n in names])
    for yy, v in zip(y, vals):
        ax.text(v * 1.03 + 0.02, yy, f"{v:.2f} ms", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, names, fontsize=9, color=TEXT)
    ax.set_xlim(0, max(vals) * 1.3)
    ax.set_xlabel(
        f"Median ms per frame, one frame at a time (+ {lat['feature_extraction']:.2f} ms feature extraction)",
        fontsize=9,
        color=TEXT2,
    )
    ax.set_title("Inference latency (laptop CPU, one thread)", loc="left", fontsize=11, color=TEXT)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "6_latency.png")
    plt.close(fig)

    # 7. Confusion matrices.
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), dpi=150)
    for ax, m in zip(axes, MODELS):
        labels = pool[m]["confusion"]["labels"]
        mat = np.array(pool[m]["confusion"]["matrix"], float)
        keep = [i for i in range(len(labels)) if mat[i].sum() or mat[:, i].sum()]
        mat, labels = mat[np.ix_(keep, keep)], [labels[i] for i in keep]
        norm = mat / np.maximum(1, mat.sum(1, keepdims=True))
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if mat[i, j]:
                    ax.text(
                        j,
                        i,
                        f"{norm[i, j]:.0%}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if norm[i, j] > 0.55 else TEXT,
                    )
        ax.set_title(m, fontsize=11, color=TEXT)
        ax.set_xlabel("Model chose", fontsize=9, color=TEXT2)
        ax.set_ylabel("Rules chose", fontsize=9, color=TEXT2)
    fig.suptitle("Confusion matrices, independent features (rows sum to 100%)", fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "7_confusion_matrices.png")
    plt.close(fig)

    # 8. Today's held-out session.
    for sid, res in report["results"]["holdout"].items():
        classes = list(res["Random forest"]["per_class"])
        fig, axes = plt.subplots(1, 2, figsize=(12, 1.8 + 0.9 * len(classes)), dpi=160, sharey=True)
        for ax, metric in zip(axes, ("precision", "recall")):
            _grouped_h(
                ax,
                [f"{c} (n={res['Random forest']['per_class'][c]['support']:,})" for c in classes],
                {m: [res[m]["per_class"][c][metric] for c in classes] for m in order},
                {m: COLORS[m] for m in order},
            )
            _pct(ax, 1.2)
            ax.set_title(metric.capitalize(), loc="left", fontsize=10, color=TEXT)
            _style(ax)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=4)
        fig.suptitle(
            f"Today's session, never used for training ({sid}, {res['Random forest']['frames']:,} frames)",
            fontsize=11,
            color=TEXT,
            x=0.01,
            ha="left",
        )
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.savefig(out / f"8_holdout_{sid}.png")
        plt.close(fig)
