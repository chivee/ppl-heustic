"""Display the independent calibration check, including every discordant score."""

import json

import numpy as np

from drive.plot import BLUE, GREEN, MUTED, NAVY, ROOT, RULE, RUST, axes, plt


def draw():
    stats = json.loads((ROOT / "confirm.json").read_text())
    rows = list(map(json.loads, (ROOT / "confirm.jsonl").read_text().splitlines()))
    cut = stats["cuts"]["impulse"]
    differences = []
    for r in rows:
        e = r["estimates"]
        if not e:
            continue
        a = e["recent"][1] > 0.75
        b = e["impulse"][1] > cut
        if a != b:
            d = r["scores"]["fast"][0] - r["scores"]["safe"][0]
            differences.append(d if a else -d)
    gaps = np.sort(differences)
    fig = plt.figure(figsize=(12.8, 7.4))
    fig.text(0.05, 0.91, "校准旧门槛后，优势还剩多少？", size=21, color=NAVY, weight="bold")
    fig.text(
        0.05,
        0.848,
        "独立复核 C、D 组    /    1024 个新初态，2048 局。每行是新估计选档减去相应对照的平均回报。",
        color=MUTED,
        size=11.5,
    )
    ax = axes(fig, [0.25, 0.58, 0.47, 0.206])
    ax.set_yticks(range(3), ["旧冲量后验，原门槛", "旧冲量后验，已校准", "切换读数后验，已校准"])
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_xlim(-6, 50)
    ax.axvline(0, c=MUTED, lw=1)
    ax.grid(axis="x", color=RULE)
    for i, (name, c) in enumerate([("original", BLUE), ("impulse", RUST), ("hybrid", GREEN)]):
        obj = stats["pooled"]["control"][name]
        l, h = obj.get("joint", obj["ci95"])
        v = obj["gap"]
        ax.plot([l, h], [i, i], lw=3.2, color=c, solid_capstyle="round")
        ax.scatter([v], [i], s=76, color=c, edgecolor="white", zorder=5)
        ax.text(
            1.05,
            i,
            f"{v:+.2f}    [{l:+.2f}, {h:+.2f}]",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=c,
            size=11,
        )
    ax.set_ylim(2.45, -0.45)
    fig.text(0.05, 0.46, "对校准后的冲量后验，只有 66 局换档", size=14, weight="bold")
    fig.text(
        0.05,
        0.405,
        "每根柱子是一局实际分差，按从低到高排列。50 局更高，16 局更低，另外 1982 局同档。",
        size=11,
        color=MUTED,
    )
    ax = axes(fig, [0.12, 0.11, 0.81, 0.235])
    ax.set_xticks([])
    ax.set_yticks([-3000, -1500, 0, 1500, 3000])
    ax.set_xlim(-1, len(gaps))
    ax.axhline(0, c=MUTED, lw=0.9)
    ax.bar(np.arange(len(gaps)), gaps, color=np.where(gaps < 0, RUST, GREEN))
    ax.grid(axis="y", color=RULE)
    fig.text(
        0.05,
        0.034,
        "已校准的两项是复核主比较，使用双侧 Bonferroni 校正区间。原门槛一行是描述性 95% 区间。",
        color=MUTED,
        size=10.5,
    )
    fig.savefig(ROOT / "confirmation.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
