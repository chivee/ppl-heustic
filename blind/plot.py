"""Optional report figures from the published numerical results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent / "results"
INK, MUTED, POS, NEG, GRID = "#102f42", "#51687b", "#006e67", "#ba4b25", "#dfe7ed"
plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
                     "font.size": 11, "axes.unicode_minus": False})


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors=MUTED)
    ax.set_axisbelow(True)


def intervals(data):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.subplots_adjust(left=.13, right=.97, top=.69, bottom=.26, wspace=.43)
    fig.text(.048, .873, "Walker2d    |    新策略相对各对照的平均回报差", size=18,
             weight="bold", color=INK)
    pairs = [v for k in ("random", "attack") for v in data[k]["paired"].values()]
    left = min([0]+[r["lo"] for r in pairs])
    right = max([0]+[r["hi"] for r in pairs])
    pad = .1 * (right - left)
    for ax, panel, title in zip(axes, ("random", "attack"),
                               ("随机留出   /   300 组", "主动攻击后换种子   /   90 组")):
        style(ax)
        ax.set_title(title, color=INK, fontsize=13, loc="left", pad=14)
        ax.set_xlim(left-pad, right+1.7*pad)
        ax.set_ylim(-.5, 2.78)
        ax.set_yticks([2, 1, 0], ["原版", "旧阈值", "固定增益"])
        ax.grid(axis="x", color=GRID)
        ax.axvline(0, color=MUTED, lw=1.1)
        for j, name in enumerate(("raw", "threshold", "fixed")):
            r = data[panel]["paired"][name]
            center = r["delta"]
            color = POS if r["lo"] > 0 else NEG if r["hi"] < 0 else MUTED
            ax.errorbar(center, 2-j, xerr=[[center-r["lo"]], [r["hi"]-center]],
                        fmt="o", ms=6, capsize=5, lw=2.5, color=color)
            ax.text(center, 2-j+.18, f"{center:+,.0f}", ha="center", va="bottom",
                    color=color, weight="bold")
    fig.text(.048, .062, "正数表示新策略回报更高。横线为按场景分层重采样、六项比较校正后的 99.17% 区间。", color=MUTED)
    fig.savefig(ROOT / "intervals.png", dpi=150)
    plt.close(fig)


def trace():
    rows = np.genfromtxt(ROOT / "trace.csv", delimiter=",", names=True)[:350]
    t = rows["step"]
    fig, (ax, lower) = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True,
                                    gridspec_kw={"height_ratios": [1.8, 1.]})
    fig.subplots_adjust(left=.11, right=.96, top=.75, bottom=.19, hspace=.19)
    fig.text(.046, .9, "何时放弃高度预测？", size=18, weight="bold", color=INK)
    for a in (ax, lower):
        style(a)
        a.grid(axis="y", color=GRID)
        a.fill_between(t, 0, 1, where=rows["using_history"].astype(bool),
                       transform=a.get_xaxis_transform(), color="#e0f4f1", step="post")
    ax.plot(t, rows["observed_z"], lw=1, color="#a5acb6", label="带噪观测")
    ax.plot(t, rows["estimated_z"], lw=2, color=POS, label="送入控制器的高度")
    ax.plot(t, rows["reference_z"], color=INK, lw=1, ls="--", label="无噪参考（仅事后核对）")
    ax.set_ylabel("躯干高度 / 米", color=MUTED)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02), borderaxespad=0)
    lower.plot(t, rows["sigma"], color=POS, lw=1.8)
    lower.axhline(np.sqrt(.00003), color=NEG, ls="--")
    lower.set_ylabel("估计噪声尺度", color=MUTED)
    lower.set_xlim(0, t[-1])
    lower.set_xlabel("步数", color=MUTED)
    fig.text(.046, .027, "随机留出第一条间歇噪声轨迹。浅绿色表示利用历史，噪声尺度低于橙线或速度接近限幅时直接用观测。", color=MUTED, size=10)
    fig.savefig(ROOT / "trace.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    intervals(json.loads((ROOT / "scores.json").read_text()))
    trace()
