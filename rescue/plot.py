"""Plot the frozen primary comparisons and sensitivity to search budget."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from causes.contest import CONTROLS, TARGETS
from causes.plot import DARK, DIM, GREEN, LABELS, MID, NAMES, RED, RULE

ROOT = Path(__file__).parent / "results"


def draw(summary, search):
    fig, axes = plt.subplots(2, 3, figsize=(13, 9.3), gridspec_kw={"height_ratios": [1.95, 1]})
    fig.subplots_adjust(left=0.188, right=0.967, bottom=0.103, top=0.815, hspace=0.67, wspace=0.23)
    fig.text(
        0.045, 0.925, "同一种子，攻击者挑出的最差分差有多大？", size=20, weight="bold", color=DARK
    )
    fig.text(
        0.045,
        0.868,
        "候选减去各对照。每行 288 个初态，点为均值，横线为 18 项比较校正后的配对区间。各列刻度独立。",
        size=12,
        color=DIM,
    )
    for j, (m, label) in enumerate(zip(CONTROLS, NAMES, strict=True)):
        a, b = axes[:, j]
        for ax in (a, b):
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6, colors=DIM, labelsize=10)
            ax.set_axisbelow(True)
        a.set_title("对" + label, pad=10, fontsize=13, color=DARK, weight="bold")
        a.set_ylim(-0.56, 5.8)
        a.xaxis.set_major_locator(MaxNLocator(nbins=4))
        a.grid(axis="x", color=RULE, lw=0.7)
        a.axvline(0, color=DIM, lw=1)
        a.set_yticks(range(5, -1, -1), LABELS if not j else [""] * 6, fontsize=11, color=DARK)
        table = [summary["pairs"][t][m] for t in TARGETS]
        lo = min(0, *(r["low"] for r in table))
        hi = max(0, *(r["high"] for r in table))
        pad = (hi - lo) * 0.127
        a.set_xlim(lo - pad, hi + pad)
        for i, r in enumerate(table):
            col = GREEN if r["low"] > 0 else RED if r["high"] < 0 else MID
            y = 5 - i
            if i % 2 == 0:
                a.axhspan(y - 0.41, y + 0.57, color="#f3f6f7", zorder=-1)
            a.plot([r["low"], r["high"]], [y, y], lw=2.6, color=col, solid_capstyle="round")
            a.scatter(r["mean"], y, s=48, color=col, edgecolor="white", zorder=3)
            a.text(
                r["mean"],
                y + 0.135,
                f"{r['mean']:+.0f}",
                ha="center",
                va="bottom",
                color=col,
                size=10.2,
                weight="bold",
            )
        seq = [r["delta"] for r in search[m]]
        b.grid(axis="y", color=RULE, lw=0.7)
        b.set_xticks(range(1, 9))
        b.yaxis.set_major_locator(MaxNLocator(nbins=4))
        b.axvline(4.5, color=DIM, lw=0.9, ls=":")
        b.plot(np.arange(1, 9), seq, lw=2.1, marker="o", ms=5.5, color=MID)
        b.set_xlabel("每个种子的提案数", color=DIM, labelpad=5)
        if min(seq) < 0 < max(seq):
            b.axhline(0, color=DIM, lw=1)
        b.margins(y=0.16)
    fig.text(
        0.045,
        0.355,
        "专攻各列对照时，候选的平均领先分数随搜索次数怎样变化？",
        fontsize=14.5,
        weight="bold",
        color=DARK,
    )
    fig.text(
        0.045,
        0.314,
        "沿用同一条搜索路径逐次取最差分差。虚线前是四个随机提案，之后有两轮定向变异。",
        fontsize=11,
        color=DIM,
    )
    fig.text(
        0.045,
        0.028,
        "上图    绿色为候选领先，红色为对照领先，紫色为区间含零。下图仅作描述。",
        size=10,
        color=DIM,
    )
    fig.savefig(ROOT / "contrasts.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(*(json.loads((ROOT / (k + ".json")).read_text()) for k in ("summary", "selection")))
