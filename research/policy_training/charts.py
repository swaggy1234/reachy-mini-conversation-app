"""Presentation charts for compare_models.py (static PNGs, light surface)."""

from __future__ import annotations
from pathlib import Path

import numpy as np


SERIES = {"Random forest": "#257de0", "MLP (64-32)": "#f47230"}  # Categorical slots 1-2, fixed order.
EXTRA = {"Original data": "#257de0", "Expanded data": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _grouped_h(
    ax,
    names: list[str],
    series: dict[str, list[float | None]],
    colors: dict[str, str],
    pct: bool = True,
    label_at: dict[str, list[float]] | None = None,
) -> None:
    """Horizontal grouped bars, one row per name, values labelled at the bar end."""
    k = len(series)
    h = 0.8 / k
    y = np.arange(len(names))[::-1]
    for i, (label, values) in enumerate(series.items()):
        offs = y + (k - 1) * h / 2 - i * h
        vals = [np.nan if v is None else v for v in values]
        ax.barh(
            offs,
            [0 if np.isnan(v) else v for v in vals],
            height=h - 0.04,
            color=colors[label],
            label=label,
            edgecolor="white",
            linewidth=1,
        )
        ends = (label_at or {}).get(label) or [0 if np.isnan(v) else v for v in vals]
        for yy, v, end in zip(offs, vals, ends):
            text = "n/a" if np.isnan(v) else (f"{v:.0%}" if pct else f"{v:.2f}")
            ax.text(end + (0.01 if pct else 0.02), yy, text, va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, names, fontsize=9, color=TEXT)


def render(report: dict, out: Path) -> None:
    """Write the RF vs MLP comparison charts for ``report`` into ``out``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    base = report["base"]
    rf, mlp = base["rf"], base["mlp"]

    # 1. Headline metrics.
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=160)
    names = ["Accuracy", "Balanced accuracy", "Macro F1"]
    keys = ["accuracy", "balanced_accuracy", "macro_f1"]
    seeds = base.get("mlp_seeds") or []
    mlp_vals = [float(np.mean([sd[k] for sd in seeds])) if seeds else mlp[k] for k in keys]
    hi = [max(sd[k] for sd in seeds) for k in keys] if seeds else mlp_vals
    _grouped_h(
        ax,
        names,
        {"Random forest": [rf[k] for k in keys], "MLP (64-32)": mlp_vals},
        SERIES,
        label_at={"MLP (64-32)": hi},
    )
    if seeds:  # Whiskers: min-max over MLP seeds (the random forest is deterministic with random_state=0).
        y = np.arange(len(names))[::-1] - 0.2
        lo = [min(sd[k] for sd in seeds) for k in keys]
        ax.hlines(y, lo, hi, color=TEXT, linewidth=1.4)
        ax.vlines(lo + hi, np.r_[y, y] - 0.08, np.r_[y, y] + 0.08, color=TEXT, linewidth=1.4)
        ax.text(0.0, -0.95, f"MLP bar = mean of {len(seeds)} seeds; whisker = min-max", fontsize=7, color=TEXT2)
    ax.set_xlim(0, 1.12)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(
        f"Held-out 30-s blocks ({rf['frames']:,} frames): random forest vs MLP", loc="left", fontsize=11, color=TEXT
    )
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "1_headline_metrics.png")
    plt.close(fig)

    # 2. Per-behaviour recall.
    classes = [c for c in report["classes"] if c in rf["per_class_recall"]]
    support = rf["per_class_support"]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=160)
    _grouped_h(
        ax,
        [f"{c}  (n={support[c]})" for c in classes],
        {
            "Random forest": [rf["per_class_recall"][c] for c in classes],
            "MLP (64-32)": [mlp["per_class_recall"][c] for c in classes],
        },
        SERIES,
    )
    ax.set_xlim(0, 1.12)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Recall per behaviour on held-out blocks (MLP: seed 0)", loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "2_per_class_recall.png")
    plt.close(fig)

    # 3. Confusion matrices side by side (row-normalised, one sequential hue).
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), dpi=160)
    for ax, (title, s) in zip(axes, (("Random forest", rf), ("MLP (64-32)", mlp))):
        labels = s["confusion"]["labels"]
        m = np.array(s["confusion"]["matrix"], dtype=float)
        norm = m / np.maximum(1, m.sum(axis=1, keepdims=True))
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right", fontsize=8, color=TEXT)
        ax.set_yticks(range(len(labels)), labels, fontsize=8, color=TEXT)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if m[i, j]:
                    ax.text(
                        j,
                        i,
                        f"{norm[i, j]:.0%}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if norm[i, j] > 0.55 else TEXT,
                    )
        ax.set_title(title, fontsize=11, color=TEXT)
        ax.set_xlabel("Model chose", fontsize=9, color=TEXT2)
        ax.set_ylabel("Rules chose", fontsize=9, color=TEXT2)
    fig.suptitle("Confusion matrices on held-out blocks (rows sum to 100%)", fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "3_confusion_matrices.png")
    plt.close(fig)

    # 4. Latency.
    fig, ax = plt.subplots(figsize=(7, 2.4), dpi=160)
    lat = {
        "Random forest": rf["latency"]["single_frame_ms_median"],
        "MLP (64-32)": mlp["latency"]["single_frame_ms_median"],
    }
    y = np.arange(len(lat))[::-1]
    ax.barh(y, list(lat.values()), height=0.5, color=[SERIES[k] for k in lat])
    for yy, (k, v) in zip(y, lat.items()):
        ax.text(v * 1.02, yy, f"{v:.2f} ms", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, list(lat), fontsize=9, color=TEXT)
    ax.set_xlim(0, max(lat.values()) * 1.25)
    ax.set_xlabel("Median time to classify one frame (ms, laptop CPU)", fontsize=9, color=TEXT2)
    ax.set_title("Inference latency per frame", loc="left", fontsize=11, color=TEXT)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "4_latency.png")
    plt.close(fig)

    # 5. MLP training curve.
    hist = base["mlp_history"]
    fig, ax = plt.subplots(figsize=(7, 3), dpi=160)
    ax.plot([h["epoch"] for h in hist], [h["val_macro_f1"] for h in hist], color=SERIES["MLP (64-32)"], linewidth=2)
    best = base["mlp_best_epoch"]
    best_val = hist[best - 1]["val_macro_f1"]
    ax.plot(
        [best], [best_val], "o", markersize=8, color=SERIES["MLP (64-32)"], markeredgecolor="white", markeredgewidth=2
    )
    ax.annotate(
        f"kept epoch {best} (val macro F1 {best_val:.2f})",
        (best, best_val),
        textcoords="offset points",
        xytext=(8, -14),
        fontsize=8,
        color=TEXT,
    )
    ax.set_xlabel("Epoch", fontsize=9, color=TEXT2)
    ax.set_ylabel("Validation macro F1", fontsize=9, color=TEXT2)
    ax.set_title("MLP early stopping on separate validation blocks", loc="left", fontsize=11, color=TEXT)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out / "5_mlp_early_stopping.png")
    plt.close(fig)

    # 6. Leakage ablation.
    leak = report.get("leakage")
    if leak:
        ab = leak["without_decision_features"]
        fig, ax = plt.subplots(figsize=(8, 3), dpi=160)
        names = [
            "RF, all 31",
            f"RF, without {len(ab['removed'])} decision features",
            "MLP, all 31",
            f"MLP, without {len(ab['removed'])} decision features",
        ]
        vals = [
            rf["balanced_accuracy"],
            ab["rf"]["balanced_accuracy"],
            mlp["balanced_accuracy"],
            ab["mlp"]["balanced_accuracy"],
        ]
        colors = [SERIES["Random forest"]] * 2 + [SERIES["MLP (64-32)"]] * 2
        y = np.arange(len(names))[::-1]
        ax.barh(y, vals, height=0.6, color=colors, edgecolor="white")
        for yy, v in zip(y, vals):
            ax.text(v + 0.01, yy, f"{v:.0%}", va="center", fontsize=9, color=TEXT)
        ax.set_yticks(y, names, fontsize=9, color=TEXT)
        ax.set_xlim(0, 1.12)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(
            "Leakage check: balanced accuracy without features the rules compute", loc="left", fontsize=11, color=TEXT
        )
        _style(ax)
        fig.tight_layout()
        fig.savefig(out / "6_leakage_ablation.png")
        plt.close(fig)

    # 7. Original models on the unseen later period (all of it: rare behaviours only occur in its first part).
    ind = report["independent"]["later_all"]
    present = ind["rf"]["classes_present"]
    sup = ind["rf"]["per_class_support"]
    fig, ax = plt.subplots(figsize=(8, 1.4 + 0.6 * len(present)), dpi=160)
    _grouped_h(
        ax,
        [f"{c}  (n={sup[c]:,})" for c in present],
        {
            "Random forest": [ind["rf"]["per_class_recall"][c] for c in present],
            "MLP (64-32)": [ind["mlp"]["per_class_recall"][c] for c in present],
        },
        SERIES,
    )
    ax.set_xlim(0, 1.12)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(
        f"Never-seen later period, 12-07 15:17-16:39 ({ind['rf']['frames']:,} frames)",
        loc="left",
        fontsize=11,
        color=TEXT,
    )
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "7_unseen_later_period_recall.png")
    plt.close(fig)

    # 8. Expanded training data, scored on the original held-out blocks (the reserved set holding the rare behaviours).
    a, b = report["base"], report["expanded"]["original_test"]
    present = [c for c in report["classes"] if c in a["rf"]["per_class_recall"]]
    series = {
        "Random forest, original data": [a["rf"]["per_class_recall"][c] for c in present],
        "MLP, original data": [a["mlp"]["per_class_recall"][c] for c in present],
        "Random forest, + later data": [b["rf"]["per_class_recall"][c] for c in present],
        "MLP, + later data": [b["mlp"]["per_class_recall"][c] for c in present],
    }
    colors = dict(zip(series, ["#257de0", "#f47230", "#00b894", "#f2a600"]))  # Categorical slots 1-4, fixed order.
    sup = a["rf"]["per_class_support"]
    fig, ax = plt.subplots(figsize=(8.5, 1.6 + 0.95 * len(present)), dpi=160)
    _grouped_h(ax, [f"{c}  (n={sup[c]})" for c in present], series, colors)
    ax.set_xlim(0, 1.15)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(
        f"Adding {report['expanded']['extra_train_frames']:,} later frames to training: recall on the original held-out blocks",
        loc="left",
        fontsize=10,
        color=TEXT,
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=4)
    _style(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "8_expanded_rare_recall.png")
    plt.close(fig)
