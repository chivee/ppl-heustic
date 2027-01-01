"""Plot all selected differences, including the negative tail."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent/"results"
NAMES = {"offset": "持续偏差", "latency": "纯延迟", "drift_lag": "漂移与延迟",
         "lag_bias": "间歇偏差与延迟", "glitches": "连续异常帧", "traction": "物理参数变化",
         "permanent": "行走中持续延迟", "intermittent": "行走中随机延迟", "blocks": "行走中分段延迟"}
INK, DIM, PLUS, MINUS = "#122f42", "#496479", "#00786f", "#c35c30"
plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
                     "axes.unicode_minus": False, "font.size": 11})


def plot(cases, report):
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
    fig.subplots_adjust(left=.169, right=.97, top=.77, bottom=.174, wspace=.14)
    fig.text(.045, .905, "Walker2d    |    攻击者选中的 216 局，新策略多得了多少分？",
             fontsize=18, color=INK, weight="bold")
    fig.text(.046, .846, "每个点是一组中直接挑出的同种子结果，菱形为均值。绿色表示领先，橙色表示落后。", color=DIM)
    y = np.arange(len(NAMES), 0, -1)
    for ax, m, title in zip(axes, ("raw", "threshold"), ("新策略减 HL 原版", "新策略减简单阈值")):
        ax.set_title(title, fontsize=13, pad=8, color=INK)
        ax.spines[:].set_visible(False)
        ax.set_xlim(-8010, 8010)
        ax.set_ylim(-.55, 9.55)
        ax.set_xticks([-7000, -3500, 0, 3500, 7000])
        ax.set_yticks([*y, 0], [*NAMES.values(), "九类等权"])
        ax.tick_params(colors=DIM, length=0, pad=8)
        ax.axhspan(-.54, .53, color="#edf5f5")
        ax.grid(axis="x", color="#e7edf1", lw=.9)
        ax.axvline(0, color="#78919e")
        ax.axhline(3.5, lw=.8, color="#cbd4da", ls="--")
        for family, top in zip(NAMES, y):
            rows = [c["rows"] for c in cases if c["case"]["family"] == family]
            delta = np.array([r["direct"]["score"]-r[m]["score"] for r in rows])
            jitter = np.linspace(-.25, .25, len(delta))
            color = [PLUS if d > 0 else MINUS if d < 0 else DIM for d in delta]
            ax.scatter(delta, top+jitter, c=color, s=18, lw=0, alpha=.66, zorder=3)
            ax.scatter(delta.mean(), top, marker="D", color=INK, ec="white", lw=.8,
                       s=48, zorder=4)
        d = report["paired"][m]
        ax.plot([d["low"], d["high"]], [0, 0], lw=3, color=INK, zorder=3)
        ax.scatter([d["mean"]], [0], color=INK, s=46, marker="D", zorder=4)
        ax.text(d["high"]+420, 0, f'{d["mean"]:+,.0f}', color=INK, weight="bold", va="center")
    fig.text(.045, .046, "每类独立搜索 24 次，每次八选一。底行横线是两项比较校正后的 97.5% 配对区间。虚线下方为补充的三类延迟。", color=DIM, size=10)
    fig.savefig(ROOT/"differences.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot([json.loads(row) for row in (ROOT/"selected.jsonl").read_text().splitlines()],
         json.loads((ROOT/"scores.json").read_text()))
