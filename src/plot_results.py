"""Draw the result charts from the CSV files in results/ into figures/."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": MUTED,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def finish(fig, ax, name, title, xlabel, ylabel):
    ax.set_title(title, pad=14)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.xaxis.grid(False)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)


def grouped_bars(ax, categories, series, fmt):
    """series: list of (label, values, colour). Draws bars with a small gap and value labels."""
    n, width = len(series), 0.36
    for i, (label, values, colour) in enumerate(series):
        xs = [c + (i - (n - 1) / 2) * (width + 0.03) for c in range(len(categories))]
        bars = ax.bar(xs, values, width, label=label, color=colour)
        for x, v in zip(xs, values):
            ax.text(x, v + 0.012, fmt(v), ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xticks(range(len(categories)), categories)


# 1. Link prediction accuracy (hidden-edge recovery). Two runs at 0.5 are averaged.
lp = pd.read_csv(RES / "link_prediction_results.csv")
lp = lp.groupby(["method", "hide_fraction"], as_index=False)["accuracy"].mean()
fracs = sorted(lp["hide_fraction"].unique())
fig, ax = plt.subplots(figsize=(7.5, 4.6))
grouped_bars(
    ax,
    [f"{int(f * 100)}% hidden" for f in fracs],
    [
        (
            "Jaccard",
            [lp[(lp.method == "jaccard") & (lp.hide_fraction == f)].accuracy.item() for f in fracs],
            BLUE,
        ),
        (
            "Adamic-Adar",
            [
                lp[(lp.method == "adamic_adar") & (lp.hide_fraction == f)].accuracy.item()
                for f in fracs
            ],
            ORANGE,
        ),
    ],
    lambda v: f"{v:.2f}",
)
ax.set_ylim(0, 0.65)
ax.legend(frameon=False, loc="upper left")
finish(
    fig,
    ax,
    "link_prediction_accuracy.png",
    "Hidden friendships recovered by link prediction",
    "Fraction of edges hidden",
    "Accuracy (top-K, K = hidden edges)",
)

# 2. Attribute inference vs masking level
fa = pd.read_csv(RES / "feature_inference_results.csv")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.plot(
    fa.mask_fraction * 100,
    fa.accuracy,
    color=BLUE,
    lw=2,
    marker="o",
    ms=8,
    mfc=BLUE,
    mec="white",
    mew=2,
)
for x, y in zip(fa.mask_fraction * 100, fa.accuracy):
    ax.annotate(
        f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9.5
    )
ax.set_xticks(fa.mask_fraction * 100)
ax.set_ylim(0.6, 0.9)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}")
finish(
    fig,
    ax,
    "feature_inference_accuracy.png",
    "Hidden attribute inferred from friends' attributes",
    "Share of nodes with the attribute hidden (%)",
    "Accuracy",
)

# 3. Seed-based re-identification vs seed fraction
sd = pd.read_csv(RES / "seed_reid_results.csv")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.plot(
    sd.seed_fraction * 100,
    sd.accuracy,
    color=BLUE,
    lw=2,
    marker="o",
    ms=8,
    mfc=BLUE,
    mec="white",
    mew=2,
)
for x, y in zip(sd.seed_fraction * 100, sd.accuracy):
    ax.annotate(
        f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9.5
    )
ax.set_xticks(sd.seed_fraction * 100)
ax.set_xlim(3, 17)
ax.set_ylim(0.90, 1.0)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}")
finish(
    fig,
    ax,
    "seed_reid_accuracy.png",
    "Re-identification accuracy by seed fraction",
    "Known seed nodes (% of graph)",
    "Top-1 accuracy (all nodes, seeds included)",
)

# 4. Structural vs embedding matching
cm = pd.read_csv(RES / "reid_method_comparison.csv").set_index("method")
ks = ["top1", "top3", "top5"]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
grouped_bars(
    ax,
    ["Top-1", "Top-3", "Top-5"],
    [
        ("Structural", [cm.loc["structural", k] for k in ks], BLUE),
        ("DeepWalk-style embeddings", [cm.loc["embeddings", k] for k in ks], ORANGE),
    ],
    lambda v: f"{v * 100:.1f}%" if v > 0.05 else f"{v * 100:.2f}%",
)
ax.set_ylim(0, 1.25)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(frameon=False, loc="upper center", ncol=2)
finish(
    fig,
    ax,
    "reid_method_comparison.png",
    "Structural matching vs embedding matching",
    "Candidate list size",
    "Re-identification accuracy",
)
print("figures written to", FIG)
