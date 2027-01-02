"""Read-only report graphic. Run using Python with Matplotlib and Noto Sans CJK."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent / "results"
NAVY = "#16364b"
MUTED = "#4e6575"
GREEN = "#007467"
RULE = "#dbe4e5"
RUST = "#b6482d"
BLUE = "#657497"
plt.rcParams.update(
    {
        "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "text.color": NAVY,
    }
)


def axes(fig, rect):
    ax = fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10)
    ax.set_axisbelow(True)
    return ax


def plot():
    q = json.loads((ROOT / "summary.json").read_text())["pooled"]
    detail = json.loads((ROOT / "value.json").read_text())
    fig = plt.figure(figsize=(12.8, 8.3))
    fig.text(0.052, 0.922, "更准的质量估计，能换来多少回报？", size=21, weight="bold")
    fig.text(
        0.052,
        0.865,
        f"Walker2d    /    两组共 512 个初态，各跑原质量和减重两局。{q['eligible']} 局实际选档，回报统计保留全部 1024 局。",
        size=11.7,
        color=MUTED,
    )
    fig.text(0.052, 0.784, "01     选档前的质量绝对误差", weight="bold", size=13)
    fig.text(0.541, 0.784, "02     提速档减常规档的整局分差", weight="bold", size=13)
    ax = axes(fig, [0.158, 0.526, 0.275, 0.212])
    ax.set_yticks(range(4), ["冲量后验", "五次中位数似然", "切换读数似然", "新后验"])
    names = ["impulse", "short", "hybrid", "recent"]
    y = [q["estimation"][k]["mae"] for k in names]
    ax.barh(range(4), y, color=[BLUE, BLUE, BLUE, GREEN], height=0.55)
    for i, v in enumerate(y):
        ax.text(v + 0.018 * max(y), i, f"{v:.4f}", va="center", size=10.2)
    ax.set_xlim(0, max(y) * 1.33)
    ax.set_xticks([])
    ax.invert_yaxis()
    ax = axes(fig, [0.603, 0.526, 0.33, 0.212])
    ax.set_yticks([0, 1], ["原质量", "减重后"])
    vals = [q["fast_minus_safe"][k] for k in ("normal", "light")]
    span = max(abs(v) for v in vals) + 1.0
    ax.barh([0, 1], vals, height=0.49, color=[GREEN if v >= 0 else RUST for v in vals])
    ax.set_xlim(min(0, min(vals)) - 0.39 * span, max(0, max(vals)) + 0.39 * span)
    ax.axvline(0, color=MUTED, lw=0.9)
    for i, v in enumerate(vals):
        ax.text(
            v + (0.04 if v > 0 else -0.04) * span,
            i,
            f"{v:+.1f}",
            ha="left" if v > 0 else "right",
            va="center",
            size=11,
        )
    ax.set_xticks([])
    ax.invert_yaxis()
    fig.text(0.052, 0.445, "03     新后验选档相对各对照的整局回报差", weight="bold", size=13)
    fig.text(0.776, 0.445, "均分差和联合校正区间", size=11, color=MUTED)
    ax = axes(fig, [0.204, 0.142, 0.53, 0.26])
    labels = ["冲量后验选档", "固定常规档", "固定提速档", "固定混合参数", "上一版 Cadence"]
    ax.set_yticks(range(5), labels)
    ax.axvline(0, color=MUTED, lw=1.2)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(axis="x", color=RULE, linewidth=0.8)
    for i, k in enumerate(("impulse", "safe", "fast", "pooled", "cadence")):
        v = q["contrasts"][k]
        mean = v["mean"]
        lo, hi = v["joint"]
        color = GREEN if lo > 0 else RUST
        ax.plot([lo, hi], [i, i], color=color, lw=2.8, solid_capstyle="round")
        ax.scatter([mean], [i], color=color, s=62, zorder=3, edgecolor="white", lw=1)
        ax.text(
            1.065,
            i,
            f"{mean:+.1f}    [{lo:+.1f}, {hi:+.1f}]",
            transform=ax.get_yaxis_transform(),
            va="center",
            size=10.7,
            color=color,
        )
    ax.set_ylim(4.55, -0.55)
    d = detail["vs"]["impulse"]
    fig.text(
        0.052,
        0.048,
        f"与冲量后验选档相比，{d['wins']} 局更高、{d['losses']} 局更低、{d['same_action']} 局同档。七项主检验按初态配对重采样并作 Bonferroni 校正。",
        color=MUTED,
        size=10.7,
    )
    fig.savefig(ROOT / "effect.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
