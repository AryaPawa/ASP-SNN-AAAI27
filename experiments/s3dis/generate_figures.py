"""generate_figures.py - Regenerate the S3DIS paper figures.

Ported/adapted under implementation-plan T26. Two figures:

  1. A conceptual schematic of the active-perception loop (no data; purely
     illustrative of the visitation sequence).
  2. The A0->A3 ablation progression on S3DIS Area 5.

Integrity note (plan §0.1): the source archive's version of figure 2 plotted
"dummy data based on typical SNN vs ANN papers" with invented mIoU/energy
numbers. That has been removed. Figure 2 here plots the paper's actual A0->A3
mIoU values (47.22 -> 47.65 -> 48.05 -> 48.50), tagged [paper, Table S9], and
titled as such, so nothing invented is presented as a measurement. Pass
--measured to supply values you actually reproduced instead.

Outputs go to results/aaai_figures/ (git-ignored); no PDF/PNG is committed.

Usage:
    python generate_figures.py
    python generate_figures.py --measured 47.3 47.8 48.1 48.6
"""

import argparse
import os

# [paper, Table S9]: S3DIS A0->A3 progressive ablation (mIoU %).
PAPER_A0_A3_MIOU = [47.22, 47.65, 48.05, 48.50]
A0_A3_LABELS = ["A0\nPointNet, T=6", "A1\n+annealed loss",
                "A2\n+rare oversample", "A3\nDGCNN, T=10"]


def _loop_schematic(ax):
    import matplotlib.patches as patches
    # A generic object outline with a 6-step visitation sequence overlaid.
    for cx, cy in [(2, 2), (7, 2)]:
        ax.add_patch(patches.Circle((cx, cy), 1, fill=False, edgecolor="gray",
                                    lw=2, ls="--", alpha=0.4))
    ax.plot([2, 4.5, 7, 7.5], [2, 4.5, 4, 2], "gray", lw=2, alpha=0.4)
    order = [(2, 2), (4.5, 5), (7, 2), (3.5, 4.5), (3, 3)]
    for rank, (x, y) in enumerate(order, start=1):
        ax.add_patch(patches.Circle((x, y), 0.8, fill=True, color="#4C72B0",
                                    alpha=0.25 + 0.12 * rank))
        ax.annotate(str(rank), (x, y), ha="center", va="center", fontsize=10,
                    fontweight="bold")
    ax.set_xlim(0, 9); ax.set_ylim(0, 7); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Active-perception loop: visitation order (schematic)",
                 fontsize=12)


def _ablation_bar(ax, values, tag):
    xs = range(len(values))
    bars = ax.bar(xs, values, color=["#B0B0B0", "#8FA8C8", "#5C82B0", "#DC143C"])
    ax.set_xticks(list(xs)); ax.set_xticklabels(A0_A3_LABELS, fontsize=9)
    ax.set_ylabel("S3DIS Area 5 mIoU (%)")
    ax.set_ylim(min(values) - 1.0, max(values) + 0.8)
    for b, v in zip(bars, values):
        ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=9)
    ax.set_title(f"S3DIS A0->A3 ablation  [{tag}]", fontsize=12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measured", type=float, nargs=4, default=None,
                    help="four [measured] A0-A3 mIoU values to plot instead")
    ap.add_argument("--out", default="results/aaai_figures")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass

    os.makedirs(a.out, exist_ok=True)
    values = a.measured if a.measured is not None else PAPER_A0_A3_MIOU
    tag = "measured" if a.measured is not None else "paper, Table S9"

    fig1, ax1 = plt.subplots(figsize=(7, 4))
    _loop_schematic(ax1)
    fig1.tight_layout()
    fig1.savefig(os.path.join(a.out, "active_perception_loop.png"), dpi=200)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    _ablation_bar(ax2, values, tag)
    fig2.tight_layout()
    fig2.savefig(os.path.join(a.out, "s3dis_ablation.png"), dpi=200)
    plt.close(fig2)

    print(f"Wrote figures to {os.path.abspath(a.out)} (values tagged [{tag}]).")


if __name__ == "__main__":
    main()
