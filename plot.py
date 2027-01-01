"""Optional plot. Requires matplotlib and a CJK font."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np

plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
                     "axes.unicode_minus": False, "font.size": 11})
root = Path(__file__).parent / 'results'
data = json.loads((root / 'stream.json').read_text())
curve = data["switch_prior"]
teal, orange, ink, grey = "#05756F", "#B65519", "#132F42", "#4E6371"
fig, (ax, forest) = plt.subplots(1, 2, figsize=(13.2, 5.7), gridspec_kw={"width_ratios":[1.2, 1]})
fig.subplots_adjust(left=.075, right=.975, top=.73, bottom=.23, wspace=.39)
fig.text(.038, .9, "当旧规律失效，模型需要几站才能调整？", size=20, color=ink, weight="bold")
fig.text(.039, .822, "3,072 个模拟站点  /  64 组配对流  /  每站 1 至 12 次试探等权计分", color=grey)
for a in (ax, forest):
    a.spines[:].set_visible(False)
    a.tick_params(length=0, pad=7, colors=grey)
    a.set_axisbelow(True)
ax.set_title("切换前后，进入各站时采用的历史权重", loc="left", color=ink, size=13, pad=14)
ax.grid(axis='y', color="#E8EDF1")
ax.axvspan(0, 11.3, color="#F4F7F8")
ax.axvline(0, color="#8596A0", lw=1)
ax.axhline(.75, color=grey, ls=(0,(4,4)), lw=1)
ax.text(-11.9,.774,"原版 revise  75%", color=grey, size=10)
ax.set_ylim(.15,1.01)
ax.set_xlim(-12.3,11.3)
ax.set_xticks([-12,-8,-4,0,4,8,11])
ax.yaxis.set_major_formatter(mt.PercentFormatter(1, decimals=0))
for key, name, col in [('to_kept','恢复旧规律',teal),('to_changed','旧规律失效',orange)]:
    ax.plot(curve["offset"],curve[key],color=col,lw=2.4,marker='o',ms=3.8,label=name)
ax.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,-.35))
ax.set_xlabel("相对站点序号（0 为切换后首站）",color=grey, labelpad=8)
forest.set_title("每 128 次请求比 revise 少几次未命中",loc="left",color=ink,size=13,pad=14)
forest.grid(axis='x',color="#E8EDF1")
forest.axvline(0,color=grey,lw=1)
forest.set_xlim(-.2,1.99)
forest.set_yticks([3,2,1,0],["无切换","一次切换","频繁切换","站点独立"])
forest.set_ylim(-.5,3.5)
forest.set_xticks([0,.5,1,1.5])
for y,key in enumerate(("independent","frequent","one_switch","constant")):
    for w,dy,col,label in [("kept",.16,teal,"规律保持"),("changed",-.16,orange,"规律改变")]:
        r = data["vs_revise"][key][w]
        x = r["saved"]
        lo, hi = r["ci97_5"]
        forest.errorbar(x,y+dy,xerr=[[x-lo],[hi-x]],fmt="o",color=col,capsize=3,
                        label=label if y==0 else None,markersize=5)
        forest.text(hi+.04,y+dy,f"{x:+.3f}",va='center',color=col,size=10)
forest.set_xlabel("正值代表自适应模型更好",color=grey,labelpad=8)
forest.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,-.35))
fig.text(.039,.025,"左图按隐藏切换位置对齐，模型看不到切换位置。右图横线为 97.5% 配对区间，频繁切换的概率为每站 1/8。",size=10,color=grey)
fig.savefig(root / "adaptive.png", dpi=150)
