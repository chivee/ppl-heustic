"""Render the pre-specified contrasts and the switch diagnostic from published data."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

OUT = Path(__file__).parent / "results"
INK, DIM, LINE = "#132e43", "#526c7d", "#dce4e9"
TEAL, BLUE = "#027769", "#32588e"
plt.rcParams.update(
    {
        "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 11,
    }
)
OBJECTIVES = {
    "break": "优先找可解反例",
    "stronger": "较强对照领先最多",
    "raw": "原版领先最多",
    "threshold": "阈值领先最多",
    "lowest": "新策略回报最低",
}


def style(ax):
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=DIM, length=0, pad=8)


def contrasts(report):
    fig, ax = plt.subplots(figsize=(11, 5.9))
    fig.subplots_adjust(left=0.18, bottom=0.19, right=0.74, top=0.79)
    fig.text(
        0.04,
        0.90,
        "Walker2d   |   攻击目标改变后，平均回报差是多少？",
        fontsize=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.041,
        0.84,
        "每个目标各做 432 次搜索，直接计入当次选中的原种子成绩。正值表示新策略领先。",
        color=DIM,
    )
    style(ax)
    ax.set_ylim(-0.5, 4.5)
    ax.set_yticks(np.arange(4, -1, -1), list(OBJECTIVES.values()))
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.grid(axis="x", color=LINE)
    ax.axvline(0, color="#718896", lw=1.2)
    for i, target in enumerate(OBJECTIVES):
        if not i % 2:
            ax.axhspan(3.5 - i, 4.5 - i, color="#f1f6f7", zorder=-1)
        for name, dy, color, marker, label in (
            ("raw", 0.17, TEAL, "o", "新策略减 HL 原版"),
            ("threshold", -0.17, BLUE, "D", "新策略减简单阈值"),
        ):
            d = report["paired"][target][name]
            y = 4 - i + dy
            ax.plot([d["low"], d["high"]], [y, y], color=color, lw=2.3, solid_capstyle="round")
            ax.scatter(
                d["mean"],
                y,
                marker=marker,
                s=50,
                color=color,
                ec="white",
                lw=0.8,
                zorder=3,
                label=label if not i else None,
            )
            ax.text(
                1.035,
                y,
                f"{d['mean']:+.0f}    [{d['low']:.0f},  {d['high']:.0f}]",
                transform=ax.get_yaxis_transform(),
                va="center",
                color=color,
                fontsize=11,
            )
    ax.text(
        1.035,
        4.53,
        "均值差与 99.5% 区间",
        color=DIM,
        transform=ax.get_yaxis_transform(),
        va="bottom",
        fontsize=10,
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.265, -0.145),
        frameon=False,
        ncol=2,
        labelcolor=INK,
        handletextpad=0.15,
        columnspacing=1,
        fontsize=10,
    )
    fig.text(0.48, 0.064, "按攻击族分层、同种子配对，十项比较同时校正。", color=DIM, fontsize=10)
    fig.savefig(OUT / "contrasts.png", dpi=160)
    plt.close(fig)


def tracking(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.7), sharey=True)
    fig.subplots_adjust(left=0.085, bottom=0.24, right=0.965, top=0.715, wspace=0.11)
    fig.text(
        0.043, 0.90, "质量突然变化后，在线估计多久能跟上？", fontsize=18, weight="bold", color=INK
    )
    fig.text(
        0.044,
        0.84,
        "每个点代表一局，竖轴为估计与实际质量倍数的绝对差。横线表示同一时点的均值。",
        color=DIM,
    )
    for ax, noise, title in zip(
        axes, (0.0, 0.003), ("公开读数无额外噪声", "观测加入标准差 0.003 的噪声")
    ):
        group = [r for r in rows if r["setting"]["sigma"] == noise]
        style(ax)
        ax.set_title(title, color=INK, pad=12)
        ax.grid(axis="y", color=LINE)
        ax.set_xlim(-0.6, 4.6)
        ax.set_ylim(-0.008, 0.20)
        ticks = [10, 50, 100, 200, 400]
        labels = []
        for j, t in enumerate(ticks):
            diffs = []
            for sign, color in [(-1, TEAL), (1, BLUE)]:
                data = [
                    abs(r["rows"]["adaptive"]["estimates"][str(t)][0] - r["setting"]["mass"])
                    for r in group
                    if (r["setting"]["mass"] - 1) * sign > 0
                    and str(t) in r["rows"]["adaptive"]["estimates"]
                ]
                diffs.extend(data)
                ax.scatter(
                    j + sign * 0.15 + np.linspace(-0.11, 0.11, len(data)),
                    data,
                    s=16,
                    color=color,
                    alpha=0.55,
                    lw=0,
                )
            labels.append(f"{t} 步\n{len(diffs)} 局")
            if diffs:
                ax.plot([j - 0.32, j + 0.32], [np.mean(diffs)] * 2, color=INK, lw=2.3)
        ax.set_xticks(range(len(ticks)), labels)
    axes[0].yaxis.set_major_locator(MaxNLocator(5))
    fig.text(0.046, 0.065, "● 变轻", color=TEAL)
    fig.text(0.14, 0.065, "● 变重", color=BLUE)
    fig.text(
        0.265,
        0.065,
        "每组各 48 局，变化幅度 8%–18%。横轴列出变化后的步数及该时点仍有观测的局数。",
        color=DIM,
        fontsize=10,
    )
    fig.savefig(OUT / "tracking.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    contrasts(json.loads((OUT / "scores.json").read_text()))
    tracking([json.loads(s) for s in (OUT / "changes.jsonl").read_text().splitlines()])
