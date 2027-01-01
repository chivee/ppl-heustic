# 复现补充实验

[程序和协议](https://github.com/chivee/ppl-heustic/commit/0fddc50)在运行前推送。统计和测试代码于揭晓前本地提交在 `aeadb7a`。正式控制器、动作接口和测量公式来自 [v0.5.0](../inertia/README.md)。本目录不修改该版的任何文件。

只核对统计可在仓库根目录使用 Python 与 NumPy。种子摘要、每组的参数、真值、逐局结局与估计时点都会核对。下列命令按原协议重新抽取配对索引，生成与存档逐字节相同的统计。

```bash
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
sha256sum -c inertia/frozen.sha256
sha256sum -c estimator/frozen.sha256
python3 -m estimator.score > "$work/summary.json"
cmp estimator/results/summary.json "$work/summary.json"
```

如需物理模拟，先按[环境说明](../inertia/reproduce.md)准备 Python、上游工具、PATH 与 PYTHONPATH。以下命令使用已准备好的 py 与 work 变量。从头重跑需使用尚不存在的输出目录。重复同一批种子只验证复现性。

```bash
"$py" -m unittest estimator.test_study
"$py" -m estimator.development > "$work/known.jsonl"
cmp estimator/results/development.jsonl "$work/known.jsonl"
"$py" -m estimator.study estimator/results/seed.txt "$work/estimator-run"
cmp estimator/results/paired.jsonl "$work/estimator-run/paired.jsonl"
# 也可用下条命令逐局核验，不改写原始记录
"$py" -m estimator.score --replay > "$work/replayed.json"
cmp estimator/results/summary.json "$work/replayed.json"
```

- [paired.jsonl](results/paired.jsonl) 每行一个独立初态。spec 包含种子和生成参数，mass 给出需要识别的真实倍数。中途切换时，变化前为默认倍数 1。真实倍数始终在控制器之外。
- rows 包含五个独立世界的分数和步数。reference 代表不按质量改变动作的驾驶策略。其 measurements 是三个估计器在该驾驶策略轨迹上旁观得到的数值。键是相对起步或切换的步数。提前结束后没有观测的时点留空。
- [summary.json](results/summary.json) 包含每个条件族、五组总体和三项配对比较。mean 和 full 分别为平均回报与走满次数。mae_by_step 仅使用同一批旁观测量，报告有效样本数和绝对误差均值。paired 中的胜、平、负以减号左侧方法为准。
- [development.jsonl](results/development.jsonl) 是十个已知反例。six 为 v0.5.0 开发前的六个反例，four 为其盲测中出现的四个反例。
