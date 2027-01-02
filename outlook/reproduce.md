# 验证 Outlook

[冻结提交](https://github.com/chivee/ppl-heustic/commit/f42143ff44dc9ffb5ca27da3a0196e7cc3f40e9f)包含代码、参数、历史回归和密钥承诺。[预注册](protocol.md)说明了盲测和后续配对检验的边界。命令均从仓库根目录执行。

## 用公开记录重算

使用 Python 3.12 和 NumPy 2.2.6。脚本校验冻结文件与密钥，按原次序重建攻击者的每次提案、选择和均分。重算和重跑分开，统计不依赖新模拟的分数。

```bash
set -eu
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
sha256sum -c --quiet outlook/frozen.sha256
python -m outlook.score > "$work/summary.json"
python -m outlook.score --selections > "$work/selections.jsonl"
python -m outlook.replay --failures > "$work/failures.jsonl"
python -m outlook.report > "$work/analysis.json"
python -m outlook.alternatives > "$work/alternatives.json"
for name in summary.json selections.jsonl failures.jsonl analysis.json alternatives.json; do
  cmp "outlook/results/$name" "$work/$name"
done
```

主评分使用冻结的 `outlook.score`。冻结版 `outlook.analysis` 的次要统计含 NumPy 整数，直接输出 JSON 会报类型错误。入口 `outlook.report` 调用同一函数，仅在序列化时将 NumPy 整数转成 Python 整数。冻结代码、攻击提案和分数均未更改。

## 完整闭环重跑

按[环境说明](../inertia/reproduce.md)准备 Gymnasium 1.2.3、MuJoCo 3.6.0、EnvPool 1.4.0 和评测库。以下示例采用本仓库云环境的路径。硬件和浮点运算差异可能被闭环动力学放大。每个策略只读取自身轨迹。开发脚本另见[开发复现](development/README.md)。

```bash
set -eu
work=$(mktemp -d)
lab=/workspace/scratch/review
export PATH="$lab/.venv/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/review:$lab/hl-policy-audit/src"
export OPENBLAS_NUM_THREADS=1
python -m unittest outlook.test_policy outlook.test_results
NPY_DISABLE_CPU_FEATURES=AVX512F python -m outlook.regression > "$work/nominal.csv"
python -m outlook.regression --known > "$work/known.jsonl"
cmp "$work/nominal.csv" outlook/results/nominal.csv
cmp "$work/known.jsonl" outlook/results/known.jsonl
python -m outlook.replay --line 1
python -m outlook.replay --all-selected
python -m outlook.contest outlook/results/seed.txt "$work/blind"
for name in search.jsonl ablation.jsonl; do
  cmp "outlook/results/$name" "$work/blind/$name"
done
python -m outlook.alternatives --simulate > "$work/alternatives.jsonl"
cmp "$work/alternatives.jsonl" outlook/results/alternatives.jsonl
```

本轮已完整重放全部 883 个不同获选点，四个策略均与日志一致。图使用 Matplotlib 3.10.8 和 Noto Sans CJK JP。运行 `python -m outlook.plot` 重建。
