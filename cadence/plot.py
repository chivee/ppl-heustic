"""Plot the frozen primary comparisons and sensitivity to search budget."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from cadence.contest import RESULTS
from causes.contest import CONTROLS, FAMILIES, TARGETS
from causes.plot import DARK, DIM, GREEN, LABELS, MID, NAMES, RED, RULE

ROOT = RESULTS
LANES = 48


def draw(summary, search):
    fig, axes = plt.subplots(2, 3, figsize=(13, 9.3), gridspec_kw={"height_ratios": [1.95, 1]})
    fig.subplots_adjust(left=0.188, right=0.967, bottom=0.103, top=0.815, hspace=0.67, wspace=0.23)
    fig.text(
        0.045, 0.925, "同一种子，攻击者挑出的最差分差有多大？", size=20, weight="bold", color=DARK
    )
    fig.text(
        0.045,
        0.868,
        "候选减去各对照。每行 576 个初态，点为均值，横线为 18 项比较校正后的配对区间。各列刻度独立。",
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


FAMILY_NAMES = (
    "持续偏差",
    "动作延迟",
    "漂移和延迟",
    "偏差和间歇延迟",
    "突发读数错误",
    "质量、摩擦和强噪声",
    "持续延迟",
    "间歇延迟",
    "分段延迟",
    "中途减重",
    "只变摩擦",
    "减重、摩擦和临时偏差",
)


def families(data):
    result = data["family"]
    rows = []
    for k in FAMILIES:
        groups = list(result[k].values())
        assert sum(g["n"] for g in groups) == LANES
        counts = [sum(g[c] for g in groups) for c in ("wins", "ties", "losses")]
        rows.append((counts, sum(g["net"] for g in groups) / LANES))
    totals = np.sum([r[0] for r in rows], axis=0)
    fig = plt.figure(figsize=(11.3, 7.35))
    fig.text(0.046, 0.911, "专攻中位数时，哪些扰动拉开了分差？", size=19, weight="bold", color=DARK)
    fig.text(
        0.046,
        0.85,
        f"每类 48 个初态。攻击者在每个初态的八个提案里选出对 Cadence 最不利的一条。共 {totals[0]} 胜、{totals[1]} 平、{totals[2]} 负。",
        size=11.3,
        color=DIM,
    )
    left = fig.add_axes([0.231, 0.112, 0.324, 0.623])
    right = fig.add_axes([0.641, 0.112, 0.275, 0.623])
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.set_ylim(-0.58, len(rows) - 0.42)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axhline(2.5, lw=1, color=RULE)
    left.set_xlim(0, LANES)
    for a, t in [(left, "获选轨迹数"), (right, "平均回报差")]:
        a.set_title(t, loc="left", color=DARK, fontsize=12, pad=12, weight="bold")
    for x, t, c in [(0.358, "胜", GREEN), (0.421, "平", DIM), (0.486, "负", RED)]:
        fig.text(x, 0.764, t, color=c, weight="bold", size=11)
    v = np.array([r[1] for r in rows])
    span = max(1, np.ptp(np.r_[0, v]))
    right.set_xlim(min(v.min(), 0) - 0.09 * span, max(v.max(), 0) + 0.09 * span)
    right.axvline(0, color=DIM, lw=0.85)
    for j, ((counts, y), name) in enumerate(zip(rows, FAMILY_NAMES, strict=True)):
        k = len(rows) - 1 - j
        left.text(-2, k, name, color=DARK, size=10.7, va="center", ha="right")
        offset = 0
        for count, color in zip(counts, (GREEN, RULE, RED), strict=True):
            if count:
                left.barh(k, count, left=offset, height=0.65, color=color)
                left.text(
                    offset + count / 2,
                    k,
                    str(count),
                    color=DARK if color == RULE else "white",
                    size=8 if count == 1 else 9.7,
                    va="center",
                    ha="center",
                    weight="bold",
                )
            offset += count
        color = GREEN if y > 0 else RED if y < 0 else DIM
        right.plot([0, y], [k, k], lw=2.6, color=color)
        right.scatter([y], [k], s=36, color=color, zorder=3)
        value = (
            f"{y:+.1f}" if abs(y) >= 0.05 else "0" if y == 0 else ("< +0.1" if y > 0 else "> −0.1")
        )
        right.annotate(
            value,
            (y, k),
            xytext=(9 if y >= 0 else -9, 0),
            textcoords="offset points",
            color=color,
            size=10,
            va="center",
            ha="left" if y >= 0 else "right",
        )
    fig.text(
        0.046,
        0.046,
        "右图为 Cadence 减去五次滚动中位数的平均回报。分组只作描述，主检验对十二类等权汇总。",
        color=DIM,
        size=10.4,
    )
    fig.savefig(RESULTS / "families.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    a = json.loads((RESULTS / "analysis.json").read_text())
    draw(json.loads((RESULTS / "summary.json").read_text()), a["budget"])
    families(a)
