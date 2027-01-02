"""The preregistered 18 contrasts from the original log, with absolute scores."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from causes.contest import CONTROLS, TARGETS

ROOT = Path(__file__).parent / "results"
LABELS = (
    "优先找可解反例",
    "最强对照领先最多",
    "原版领先最多",
    "阈值领先最多",
    "中位数领先最多",
    "候选自身回报最低",
)
NAMES = ("HL 原版", "简单阈值", "中位数 5")
DARK, DIM, RULE = "#112f40", "#536b78", "#dce4e8"
GREEN, RED, MID = "#007869", "#b2422b", "#64678a"
plt.rcParams.update(
    {"font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False}
)


def plot(summary):
    fig, axes = plt.subplots(1, 3, figsize=(12.7, 6.6), sharey=True, sharex=True)
    fig.subplots_adjust(top=0.728, left=0.181, right=0.975, bottom=0.20, wspace=0.09)
    fig.text(
        0.036,
        0.889,
        "主动攻击下，候选比三种对照多得多少分？",
        fontsize=19,
        weight="bold",
        color=DARK,
    )
    fig.text(
        0.036,
        0.827,
        "每行 288 个原始种子，每个目标八选一。点为配对均分差，线为多重比较校正后的区间。",
        fontsize=12,
        color=DIM,
    )
    bounds = np.array(
        [[summary["pairs"][t][m][k] for k in ("low", "high")] for t in TARGETS for m in CONTROLS]
    )
    lo, hi = min(0, bounds.min()), max(0, bounds.max())
    pad = (hi - lo) * 0.13
    for ax, m, title in zip(axes, CONTROLS, NAMES, strict=True):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=RULE, lw=0.7)
        ax.axvline(0, color=DIM, lw=1.2)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(-0.6, 5.85)
        ax.set_title("减去" + title, fontsize=12, color=DARK, pad=10)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.tick_params(length=0, labelsize=10, colors=DIM, pad=7)
        ax.tick_params(axis="y", labelsize=11, colors=DARK, pad=12)
        for i, t in enumerate(TARGETS):
            r = summary["pairs"][t][m]
            y = 5 - i
            if i % 2 == 0:
                ax.axhspan(y - 0.42, y + 0.56, color="#f1f5f7", zorder=-1)
            col = GREEN if r["low"] > 0 else (RED if r["high"] < 0 else MID)
            ax.plot([r["low"], r["high"]], [y, y], color=col, lw=2.5, solid_capstyle="round")
            ax.scatter(r["mean"], y, s=47, color=col, edgecolor="white", lw=0.75, zorder=3)
            ax.text(
                r["mean"],
                y + 0.13,
                f"{r['mean']:+.0f}",
                ha="center",
                va="bottom",
                fontsize=10,
                color=col,
                weight="bold",
            )
    axes[0].set_yticks(np.arange(5, -1, -1), LABELS)
    for i, (color, label) in enumerate(
        ((GREEN, "候选领先"), (RED, "对照领先"), (MID, "区间包含零"))
    ):
        fig.text(0.181 + 0.15 * i, 0.081, "●  " + label, fontsize=10.5, color=color)
    fig.text(
        0.967,
        0.081,
        "Walker2d    /    12 类扰动    /    18 项比较",
        ha="right",
        fontsize=10.5,
        color=DIM,
    )
    fig.savefig(ROOT / "contrasts.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(json.loads((ROOT / "summary.json").read_text()))
