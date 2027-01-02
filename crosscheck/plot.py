"""Plot the simultaneous intervals and the family breakdown for median attacks."""

import json
from unittest.mock import patch

import numpy as np

from causes.contest import FAMILIES, LANES
from causes.plot import DARK, DIM, GREEN, RED, RULE, plt
from crosscheck.contest import RESULTS
from rescue import plot as paired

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
        f"每类 24 个初态。攻击者在每个初态的八个提案里选出对 Crosscheck 最不利的一条。共 {totals[0]} 胜、{totals[1]} 平、{totals[2]} 负。",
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
    left.set_xlim(0, 24)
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
        left.text(-1, k, name, color=DARK, size=10.7, va="center", ha="right")
        offset = 0
        for count, color in zip(counts, (GREEN, RULE, RED), strict=True):
            if count:
                left.barh(k, count, left=offset, height=0.65, color=color)
                left.text(
                    offset + count / 2,
                    k,
                    str(count),
                    color=DARK if color == RULE else "white",
                    size=9.7,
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
        "右图为 Crosscheck 减去五次滚动中位数的平均回报。分组只作描述，主检验对十二类等权汇总。",
        color=DIM,
        size=10.4,
    )
    fig.savefig(RESULTS / "families.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    analysis = json.loads((RESULTS / "analysis.json").read_text())
    with patch.object(paired, "ROOT", RESULTS):
        paired.draw(json.loads((RESULTS / "summary.json").read_text()), analysis["budget"])
    families(analysis)
