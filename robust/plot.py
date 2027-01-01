"""Optional report graphic for the selected discovery seeds and fresh trajectories."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

ROOT = Path(__file__).parent / "results"
plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
                     "font.size": 11, "axes.unicode_minus": False})
INK, MUTED, TEAL = "#122e42", "#466073", "#006e67"
LABEL = {"offset": "持续偏差", "latency": "纯延迟", "drift_lag": "漂移与延迟",
         "lag_bias": "间歇偏差与延迟", "glitches": "连续异常帧", "traction": "物理参数变化"}
METHODS = [("raw", "HL 原版", "#597188", "s"), ("threshold", "简单阈值", "#ca681e", "^"),
           ("full", "新策略", TEAL, "o")]


def draw(data):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.9), sharey=True)
    fig.subplots_adjust(left=.15, right=.965, top=.73, bottom=.18, wspace=.14)
    fig.text(.045, .895, "Walker2d    |    专门攻击新策略时，各方法的平均回报",
             size=18, weight="bold", color=INK)
    y = list(range(6, -1, -1))
    for ax, panel, title in zip(axes, ("selected", "fresh"),
                                ("搜索选中的原始轨迹  /  96 局", "相同扰动参数，更换种子  /  288 局")):
        cases = [data[panel]["by_family"][f] for f in LABEL] + [data[panel]["overall"]]
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, colors=MUTED)
        ax.set_title(title, loc="left", pad=12, fontsize=13, color=INK)
        ax.set_xlim(0, 8000)
        ax.set_ylim(-.48, 6.5)
        ax.set_xticks([0, 2000, 4000, 6000, 8000])
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_yticks(y, list(LABEL.values()) + ["六类等权"])
        ax.axhspan(-.49, .49, color="#edf5f5")
        ax.grid(axis="x", color="#e5eaef")
        for j, case in zip(y, cases):
            means = [case["methods"][m]["mean"] for m, *_ in METHODS]
            ax.hlines(j, min(means), max(means), color="#c2cdd5", lw=1.5)
        for dy, (m, name, col, marker) in zip([.17, 0, -.17], METHODS):
            means = [case["methods"][m]["mean"] for case in cases]
            ax.scatter(means, [j+dy for j in y], marker=marker, color=col, edgecolors="white", linewidths=.9,
                       s=65, zorder=3, label=name)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper left",
               bbox_to_anchor=(.033, .872), ncol=3, labelcolor=INK, handletextpad=.25)
    fig.text(.045, .036, "回报越高越好。左图的轨迹按新策略的失败程度挑选，右图用每组参数的三个新种子独立复测。", color=MUTED)
    fig.savefig(ROOT / "targets.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw(json.loads((ROOT / "scores.json").read_text()))
