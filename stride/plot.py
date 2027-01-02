"""Contrast search budgets, and locate the loss against the rolling median by family."""

import json
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt

import rescue.plot as figure
from causes.plot import DARK, DIM, GREEN, RED, RULE

LABELS = {
    "offset": "持续偏差",
    "latency": "延迟起止变化",
    "drift_lag": "漂移和延迟",
    "lag_bias": "偏差和间歇延迟",
    "glitches": "成串观测异常",
    "traction": "质量、摩擦、强噪声",
    "permanent": "持续延迟",
    "intermittent": "随机延迟",
    "blocks": "分段延迟",
    "unload": "中途减重",
    "surface": "中途改变摩擦",
    "combined": "减重、摩擦、临时偏差",
}


def gap(row):
    return row["mean"]["walker"] - row["mean"]["median5"]


def families(summary, root):
    attacked = summary["targets"]["median5"]
    unselected = summary["first_four"]
    order = sorted(LABELS, key=lambda k: gap(attacked[k]))
    fig = plt.figure(figsize=(12, 7.7))
    ax = fig.add_axes([0.24, 0.124, 0.51, 0.67])
    ax.spines[:].set_visible(False)
    ax.set_xlim(-3280, 1080)
    ax.set_ylim(-0.6, 11.6)
    ax.xaxis.grid(True, color=RULE, linewidth=0.7)
    ax.axvline(0, color=DIM, linewidth=1)
    ax.tick_params(length=0, pad=10, labelcolor=DIM)
    ax.set_xticks([-3000, -2000, -1000, 0, 1000])
    ax.set_yticks(range(11, -1, -1), [LABELS[k] for k in order], fontsize=11, color=DARK)
    for i, k in enumerate(order):
        y = 11 - i
        start, end = gap(unselected[k]), gap(attacked[k])
        ax.plot([start, end], [y, y], color="#96acb4", lw=2)
        ax.scatter(start, y, c=GREEN, marker="D", s=35, zorder=3)
        ax.scatter(end, y, c=RED, s=59, edgecolor="white", lw=0.6, zorder=4)
        for x, word, color in [
            (1.07, f"{end:+.0f}", RED),
            (1.29, str(attacked[k]["full"]["walker"]), DARK),
            (1.43, str(attacked[k]["full"]["median5"]), DARK),
        ]:
            ax.text(
                x,
                y,
                word,
                color=color,
                fontsize=11,
                ha="right",
                va="center",
                transform=ax.get_yaxis_transform(),
            )
    for x, word in [(1.07, "分差"), (1.29, "Stride"), (1.43, "中位数")]:
        ax.text(
            x,
            12.0,
            word,
            fontsize=10.5,
            ha="right",
            va="center",
            color=DIM,
            transform=ax.get_yaxis_transform(),
        )
    fig.text(
        0.045, 0.924, "哪些扰动让 Stride 输给短窗口中位数？", fontsize=19, weight="bold", color=DARK
    )
    fig.text(
        0.045,
        0.864,
        "每一行共用 24 个初态。横轴为 Stride 减中位数的平均回报，右表为攻击后的分差和走满局数。",
        fontsize=11.8,
        color=DIM,
    )
    fig.text(
        0.045,
        0.034,
        "绿色菱形为前四个随机提案的均值，红点为专攻中位数、每个初态八选一的均值。分组结果只作描述。",
        fontsize=11,
        color=DIM,
    )
    fig.savefig(root / "families.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).parent / "results"
    summary = json.loads((root / "summary.json").read_text())
    with patch.object(figure, "ROOT", root):
        figure.draw(summary, json.loads((root / "selection.json").read_text()))
    families(summary, root)
