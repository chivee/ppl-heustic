# 验证 Crosscheck

[冻结提交](https://github.com/chivee/ppl-heustic/commit/a186b83cb9c85d1ddf2fe66abbc7a1d2aa28d303)包含代码、参数、历史回归和密钥承诺。[预注册](protocol.md)说明了盲测和后续配对检验的边界。命令均从仓库根目录执行。

## 用公开记录重算

使用 Python 3.12 和 NumPy 2.2.6。脚本校验冻结文件与密钥，按原次序重建攻击者的每次提案、选择和均分。重算和重跑分开，统计不依赖新模拟的分数。

```bash
set -eu
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
sha256sum -c --quiet crosscheck/frozen.sha256
python -m crosscheck.score > "$work/summary.json"
python -m crosscheck.score --selections > "$work/selections.jsonl"
python -m crosscheck.replay --failures > "$work/failures.jsonl"
python -m crosscheck.analysis > "$work/analysis.json"
python -m crosscheck.compare > "$work/compare.json"
for name in summary.json selections.jsonl failures.jsonl analysis.json compare.json; do
  cmp "crosscheck/results/$name" "$work/$name"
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
python -m unittest crosscheck.test_policy crosscheck.test_results
NPY_DISABLE_CPU_FEATURES=AVX512F python -m crosscheck.regression > "$work/nominal.csv"
python -m crosscheck.regression --known > "$work/known.jsonl"
cmp "$work/nominal.csv" crosscheck/results/nominal.csv
cmp "$work/known.jsonl" crosscheck/results/known.jsonl
python -m crosscheck.replay --line 1
python -m crosscheck.replay --all-selected
python -m crosscheck.contest crosscheck/results/seed.txt "$work/blind"
for name in search.jsonl ablation.jsonl; do
  cmp "crosscheck/results/$name" "$work/blind/$name"
done
python -m crosscheck.compare --simulate > "$work/matched.jsonl"
cmp "$work/matched.jsonl" crosscheck/results/matched.jsonl
```

图使用 Matplotlib 3.10.8 和 Noto Sans CJK JP。运行 `python -m crosscheck.plot` 重建。
