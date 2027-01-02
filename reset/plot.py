"""Display the same 32 independent starting states before and after selection."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent / "results"
DARK, DIM, RULE = "#112f40", "#536b78", "#dce4e8"
plt.rcParams.update(
    {"font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False}
)


def plot(summary):
    fig, ax = plt.subplots(figsize=(10.6, 5.3))
    fig.subplots_adjust(top=0.71, left=0.205, right=0.958, bottom=0.182)
    fig.text(
        0.041,
        0.884,
        "同一批初态，八选一如何改变控制器的优势？",
        fontsize=17,
        color=DARK,
        weight="bold",
    )
    fig.text(
        0.041,
        0.804,
        "三种扰动叠加  /  32 个种子  /  点为新规则减对照的平均回报差，横线为 99% 配对区间",
        fontsize=11,
        color=DIM,
    )
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE, lw=0.8)
    ax.axvline(0, color=DIM, lw=1.2)
    ax.set_xlim(-2260, 1700)
    ax.set_ylim(-0.57, 4.57)
    ax.set_yticks(
        [4, 3, 2, 1, 0], ["HL 原版", "简单阈值", "中位数 5", "关闭联合校正", "上轮联合校正"]
    )
    ax.tick_params(length=0, labelsize=10, colors=DIM, pad=7)
    ax.tick_params(axis="y", labelsize=11, colors=DARK, pad=10)
    for i, (key, color) in enumerate((("initial", "#047769"), ("attacked", "#b2422b"))):
        for j, m in enumerate(("raw", "threshold", "median5", "uncorrected", "joint")):
            r = summary[key]["comparisons"][m]
            y = 4.16 - j - 0.32 * i
            if not i and j % 2 == 0:
                ax.axhspan(4 - j - 0.49, 4 - j + 0.49, color="#f3f6f8", zorder=-1)
            ax.plot([r["low"], r["high"]], [y, y], color=color, lw=2.3, solid_capstyle="round")
            ax.scatter(r["mean"], y, s=43, color=color, edgecolor="white", lw=0.7, zorder=4)
            ax.text(
                r["high"] + 65,
                y,
                f"{r['mean']:+.0f}",
                ha="left",
                va="center",
                color=color,
                fontsize=10,
                weight="bold",
            )
    fig.text(0.205, 0.048, "●  前四个提案的种子内均值", color="#047769", fontsize=10.5)
    fig.text(0.57, 0.048, "●  专挑中位数领先最多的提案", color="#b2422b", fontsize=10.5)
    fig.savefig(ROOT / "selection.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(json.loads((ROOT / "summary.json").read_text()))
