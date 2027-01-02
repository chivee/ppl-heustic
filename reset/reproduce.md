# 反向跳变实验复现

[16dc2de](https://github.com/chivee/ppl-heustic/commit/16dc2de) 包含策略、攻击程序、评分、密钥承诺和回归。全部命令在仓库根目录运行。先按[主实验说明](../causes/reproduce.md#在模拟器中重放)准备 py、work、PYTHONPATH 和 OPENBLAS_NUM_THREADS。只核对搜索记录、攻击选择与统计文件时只需 Python 3.12 和 NumPy 2.2.6。

```bash
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
python3 -m reset.study > "$work/summary.json"
cmp reset/results/summary.json "$work/summary.json"
python3 -m unittest reset.test_results
```

[总结记录](results/summary.json)的 selection 包含每个新种子的八条路径行号及获选行号，对应 [search.jsonl](results/search.jsonl)，从 1 开始。程序用公开密钥重建所有提案和变异，再按原始成绩逐个核对评选。late_errors 先分别计算各轨迹在偏差结束后第 10–49 步的平均绝对误差，再对两个控制器共同有完整校正窗口的轨迹求平均，依次为高度和俯仰角。count 为窗口内实际处于校正步态的帧数。before 和 after 统计的则是全部校正步态的误差之和。真实误差只供评分使用。

## 重放所有方法

```bash
"$py" -m unittest reset.test_study reset.test_results
"$py" -m reset.development > "$work/development.jsonl"
cmp reset/results/development.jsonl "$work/development.jsonl"
"$py" -m reset.known --known > "$work/known.jsonl"
cmp reset/results/known.jsonl "$work/known.jsonl"
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m reset.known > "$work/nominal.csv"
cmp causes/results/nominal.csv "$work/nominal.csv"
"$py" -m reset.study --replay > "$work/replay.json"
cmp reset/results/summary.json "$work/replay.json"
"$py" -m reset.study --key reset/results/seed.txt --output "$work/rebuild"
cmp reset/results/search.jsonl "$work/rebuild/search.jsonl"
```

[开发重放](development.py)记录了上一轮 72 个点上候选的回报和步数，含 24 个叠加扰动点。程序根据之前发现的持续错误校正设计，检测阈值、偏差上限和清零容差为启发式选择，参考过原有扰动范围。开发时已经看到这些点的结果，未将其计入独立试验。新评测只覆盖三种扰动叠加的一类，不能替代[十二类主比较](../causes/protocol.md)。自建工作流的密钥由实验方保管。

安装 Matplotlib 和 Noto Sans CJK JP 字体后，可执行 `python3 -m reset.plot` 重画图表。重建文中的两个逐点补充计数可用以下代码。

```python
from reset.study import verify

log, picks = verify()
matched = [log[c] for c in picks if all(log[c][m]["count"] == 40 for m in ("joint","reset"))]
better = [r for r in matched if r["reset"]["later"][1] < r["joint"]["later"][1]]
print(len(better), sum(r["reset"]["score"] > r["joint"]["score"] for r in better))
for c in picks:
    r = log[c]
    if r["reset"]["steps"] < 500 and any(
        r[m]["steps"] >= 900 and r[m]["score"] >= 4000 for m in ("raw","threshold","median5")
    ):
        print(c.seed, r["reset"]["steps"], r["reset"]["uses"])
```
