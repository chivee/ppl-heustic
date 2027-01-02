"""Plot paired scores and additive contributions relative to the median."""

import json
from pathlib import Path
from unittest.mock import patch

from matplotlib import pyplot as plt

import rescue.plot as primary
from causes.plot import DARK, DIM, GREEN, RED, RULE

ROOT = Path(__file__).resolve().parent / "results"


def contributions(a):
    fig = plt.figure(figsize=(11.5, 5.85))
    fig.text(
        0.052,
        0.885,
        "同一种子下，哪些动作改变了相对中位数的得分？",
        fontsize=18.5,
        weight="bold",
        color=DARK,
    )
    fig.text(
        0.052,
        0.807,
        "每项为该类轨迹的总分差除以全组局数。三项相加等于全组平均分差，未改变动作的轨迹贡献为零。",
        fontsize=11.2,
        color=DIM,
    )
    groups = (("first_four", "随机提案", 1152), ("median5", "专攻中位数", 288))
    for i, (key, title, n) in enumerate(groups):
        ax = fig.add_axes([0.158 + 0.434 * i, 0.22, 0.377, 0.44])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", labelcolor=DIM, length=0, pad=8)
        ax.set_xlim(-270, 205)
        ax.set_ylim(-0.53, 2.53)
        ax.set_xticks([-200, -100, 0, 100])
        ax.set_yticks(
            [2, 1, 0], ["相位反馈", "近端恢复", "提前恢复"] if i == 0 else [], fontsize=11.7
        )
        ax.xaxis.grid(True, color=RULE, lw=0.8)
        ax.set_axisbelow(True)
        ax.axvline(0, color=DIM, lw=1)
        d = a["actions"][key]
        total = sum(y["net"] for y in d.values()) / n
        ax.set_title(
            f"{title}   {n} 局      合计 {total:+.1f} 分",
            fontsize=12.7,
            pad=14,
            color=DARK,
            weight="bold",
        )
        for y, branch in zip([2, 1, 0], ["phase", "near", "early"]):
            val = d[branch]["net"] / n
            c = GREEN if val > 0 else RED
            ax.barh(y, val, height=0.42, color=c)
            ax.text(
                val + (7 if val > 0 else -7),
                y,
                f"{val:+.1f}",
                ha="left" if val > 0 else "right",
                va="center",
                fontsize=11.3,
                color=c,
                weight="bold",
            )
    fig.text(
        0.052,
        0.062,
        "左图每个初态四个随机提案。右图每个初态从八个提案中选择中位数优势最大的一个。两组触发动作的条件不同。",
        fontsize=10.6,
        color=DIM,
    )
    fig.savefig(ROOT / "decisions.png", dpi=150, facecolor="white")
    plt.close(fig)


def example():
    import numpy as np

    from causes.plot import MID

    x = np.genfromtxt(ROOT / "example.csv", delimiter=",", skip_header=1)
    t, base, z, _, score, height, _ = x.T
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4))
    fig.subplots_adjust(left=0.085, right=0.956, wspace=0.26, bottom=0.21, top=0.688)
    fig.text(
        0.041,
        0.885,
        "仿真正确预测了短期收益，为什么整局仍少得 3477 分？",
        size=18,
        weight="bold",
        color=DARK,
    )
    fig.text(
        0.041,
        0.793,
        "漂移与动作延迟叠加的第 200 号提案。两种控制器在第 298 步前完全一致，浅色区域为动作搜索采用的 180 步。",
        size=11,
        color=DIM,
    )
    a, b = axes
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.7, color=RULE)
        ax.tick_params(length=0, pad=7, colors=DIM)
        ax.axvspan(298, 478, color="#edf3f1", zorder=-2)
        ax.set_xlabel("已执行步数", color=DIM)
    a.set_xlim(260, 561)
    a.set_ylim(0.72, 1.55)
    a.set_xticks([298, 360, 420, 478, 536])
    a.set_ylabel("躯干高度（米）", color=DIM)
    a.axhline(0.8, ls="--", color=DIM, lw=1.0)
    a.plot(t, z, lw=1.45, color=GREEN)
    a.plot(t, height, lw=1.55, color=MID)
    a.scatter([536], [height[536]], s=38, color=RED, zorder=5)
    a.annotate(
        "第 536 步跌破 0.8 米",
        xy=(536, height[536]),
        xytext=(371, 0.87),
        arrowprops={"arrowstyle": "->", "color": RED},
        color=RED,
        fontsize=10.6,
    )
    b.set_xlim(255, 1010)
    b.set_ylim(900, 7300)
    b.set_xticks([298, 478, 600, 800, 1000])
    b.set_ylabel("累计回报", color=DIM)
    b.plot(t, base, color=GREEN, lw=2.6)
    b.plot(t, score, color=MID, lw=2.2)
    b.plot([536, 1000], [score[536]] * 2, color=MID, lw=1.2, ls=":")
    b.scatter([478, 536], [score[478], score[536]], s=30, c=[MID, RED], zorder=4)
    b.annotate(
        "第 478 步领先 29 分",
        xy=(478, score[478]),
        xytext=(290, 4900),
        arrowprops={"arrowstyle": "->", "color": MID},
        color=MID,
        fontsize=10.6,
    )
    b.text(988, 6800, "中位数   6703", ha="right", color=GREEN, weight="bold")
    b.text(990, 2660, "Balance   3226", ha="right", color=MID, weight="bold")
    fig.text(0.085, 0.048, "中位数 5", color=GREEN, weight="bold")
    fig.text(0.171, 0.048, "Balance", color=MID, weight="bold")
    fig.text(
        0.285,
        0.048,
        "右图虚点线标记提前结束后的最终得分。该轨迹揭晓后选取，示例不代表平均效果。",
        color=DIM,
        fontsize=10.5,
    )
    fig.savefig(ROOT / "example.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    example()
    a = json.loads((ROOT / "analysis.json").read_text())
    with patch.object(primary, "ROOT", ROOT):
        primary.draw(json.loads((ROOT / "summary.json").read_text()), a["budget"])
    contributions(a)
