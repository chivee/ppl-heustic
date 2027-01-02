"""Plot the advantage over the strongest of the four controls in each row."""

import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results"


def draw(rows):
    parts = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 478" width="1100" height="478" role="img" aria-labelledby="title desc">
<title id="title">Belief 对各问题最低伪遗憾基线的优势</title>
<desc id="desc">点表示平均伪遗憾减少量，线表示各组分别校正 24 项比较后的区间。两组最小的优势都出现在 P3。</desc>
<rect width="1100" height="478" rx="14" fill="#f7fafc"/>
<g font-family="system-ui, Noto Sans CJK SC, sans-serif" font-size="16" fill="#173144">"""
    ]

    def label(x, y, txt, size=16, bold=400, anchor="start", color="#173144"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}" fill="{color}">{txt}</text>'
        )

    def line(x1, y1, x2, y2, color="#cfdae3", width=1):
        parts.append(
            f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    label(28, 39, "对各问题最强基线，平均少损失多少奖励？", 24, 700)
    label(
        28, 68, "以累计伪遗憾之差衡量，越靠右越好。点为均值，线为组内 24 项比较校正后的区间。", 16
    )
    for j, (panel, title, color) in enumerate(
        [
            ("fresh", "固定日程  ·  每题 1,024 条新流", "#006c66"),
            ("perturbed", "扰动日程  ·  每题 256 条新流", "#3059a3"),
        ]
    ):
        x = 28 + j * 540
        label(x, 111, title, 19, 650, color=color)
        origin = x + 128
        for tick in range(0, 121, 30):
            pos = origin + tick * 2.5
            line(pos, 135, pos, 394, "#8698aa" if tick == 0 else "#dbe4ec")
            label(pos, 416, tick, 14, 400, "middle", "#506379")
        for p in range(6):
            pool = [r for r in rows if r["panel"] == panel and r["problem"] == str(p) and r["lo"]]
            assert len(pool) == 4
            r = min(pool, key=lambda r: float(r["regret"]))
            y = 153 + p * 45
            label(x, y + 5, "P" + str(p), 17, 650)
            label(x + 39, y + 5, r["method"], 16, 400, color="#506379")
            lo, mid, hi = [origin + 2.5 * float(r[k]) for k in ["lo", "advantage", "hi"]]
            line(lo, y, hi, y, color, 3)
            for pos in (lo, hi):
                line(pos, y - 4, pos, y + 4, color, 2)
            parts.append(
                f'<circle cx="{mid}" cy="{y}" r="6.2" fill="{color}" stroke="white" stroke-width="1.5"/>'
            )
            label(x + 493, y + 5, round(float(r["advantage"]), 1), 17, 650, "end", color)
    label(
        28,
        456,
        "SMPyBandits P0–P5 本地重建   /   每条流 20,000 步   /   上游四个程序与 Belief 共享相同的潜在奖励",
        15,
        color="#506379",
    )
    return "\n".join(parts + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    with (OUT / "bandit_table.csv").open() as fp:
        (OUT / "bandit.svg").write_text(draw(list(csv.DictReader(fp))))
