# 验证 Cadence

[冻结提交](https://github.com/chivee/ppl-heustic/commit/9691bf1dcf5d456739dd4cc229e82dcdedfbe509)包含代码、参数、历史回归和密钥承诺。[预注册](protocol.md)说明了盲测和后续配对检验的边界。命令均从仓库根目录执行。

## 用公开记录重算

使用 Python 3.12 和 NumPy 2.2.6。脚本校验冻结文件与密钥，按原次序重建攻击者的每次提案、选择和均分。重算和重跑分开，统计不依赖新模拟的分数。

```bash
set -eu
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
sha256sum -c --quiet cadence/frozen.sha256
sha256sum -c --quiet cadence/results.sha256
python -m cadence.score > "$work/summary.json"
python -m cadence.score --selections > "$work/selections.jsonl"
python -m cadence.replay --failures > "$work/failures.jsonl"
python -m cadence.analysis > "$work/analysis.json"
python -m cadence.compare > "$work/compare.json"
python -m cadence.decisions > "$work/decisions.json"
python -m cadence.mixture > "$work/mixture.json"
python -m cadence.mixture --html > "$work/mixture.html"
for name in summary.json selections.jsonl failures.jsonl analysis.json compare.json decisions.json mixture.json mixture.html; do
  cmp "cadence/results/$name" "$work/$name"
done
```

## 完整闭环重跑

按[环境说明](../inertia/reproduce.md)准备 Gymnasium 1.2.3、MuJoCo 3.6.0、EnvPool 1.4.0 和评测库。以下示例采用本仓库云环境的路径。硬件和浮点运算差异可能被闭环动力学放大。每个策略只读取自身轨迹。开发脚本另见[开发复现](development/README.md)。

```bash
set -eu
work=$(mktemp -d)
lab=/workspace/scratch/review
export PATH="$lab/.venv/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/review:$lab/hl-policy-audit/src"
export OPENBLAS_NUM_THREADS=1
python -m unittest cadence.test_policy cadence.test_results
NPY_DISABLE_CPU_FEATURES=AVX512F python -m cadence.regression > "$work/nominal.csv"
python -m cadence.regression --known > "$work/known.jsonl"
cmp "$work/nominal.csv" cadence/results/nominal.csv
cmp "$work/known.jsonl" cadence/results/known.jsonl
python -m cadence.replay --line 1
python -m cadence.replay --all-selected
python -m cadence.contest cadence/results/seed.txt "$work/blind"
for name in search.jsonl ablation.jsonl; do
  cmp "cadence/results/$name" "$work/blind/$name"
done
python -m cadence.compare --simulate > "$work/matched.jsonl"
cmp "$work/matched.jsonl" cadence/results/matched.jsonl
python -m cadence.decisions --simulate > "$work/decisions.jsonl"
cmp "$work/decisions.jsonl" cadence/results/decisions.jsonl
python -m cadence.failures > "$work/removals.json"
cmp "$work/removals.json" cadence/results/removals.json
```

图使用 Matplotlib 3.10.8 和 Noto Sans CJK JP。运行 `python -m cadence.plot` 重建。

## 揭晓后补充的分析

* [控制分支](decisions.py)在首提案与专攻中位数的原获选点上改变第 210 步以后的控制。单项消融中首提案已在冻结的试验中运行，重复点须逐项相等。对两个集合中的每个相位切换点另跑一个固定速度对照。未切换点的两种动作序列保持相同，贡献零分差。按盲测组与扰动族分层，使用 default_rng(72481) 配对重采样 20000 次，给出描述性双侧 95% 区间。没有重新选择攻击点。
* [去除扰动](failures.py)保留九条反例的种子与其它参数，每次清除某个通道的噪声和偏差、全部传感器误差、延迟、质量变化或摩擦变化中的一项。仅测试原本存在的扰动。
* [环境比例](mixture.py)在相同的获选点上改变原九类与新增三类的总权重。运行 `python -m cadence.mixture --share 0.1` 将新增三类设为 10%。下载 [mixture.html](results/mixture.html) 后可在本地浏览器拖动滑块查看，不依赖网络。

这些检查不改变冻结的协议、候选、原始评分和选择。
