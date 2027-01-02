# 重算 Drive

[冻结提交](https://github.com/chivee/ppl-heustic/commit/3c6c4b24d9fdc020a93cb6210b3bcb947e4f02df)固定控制器、扰动生成、统计逻辑、重放方法及密钥摘要。[协议](protocol.md)定义七项检验。冻结后增加的误差分解、图表和交互页只读取结果。

## 环境

从仓库根目录运行。参考[仿真环境说明](../inertia/reproduce.md)，本次使用 Python 3.12、NumPy 2.2.6、EnvPool 1.4.0、Gymnasium 1.2.3、MuJoCo 3.6.0 和 hl-policy-audit。云环境中的路径如下。

```bash
set -eu
work=$(mktemp -d)
lab=/workspace/scratch/review
export PATH="$lab/.venv/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/review:$lab/hl-policy-audit/src"
export OPENBLAS_NUM_THREADS=1
```

## 从原始记录重算

```bash
sha256sum -c --quiet drive/frozen.sha256
sha256sum -c --quiet drive/results.sha256
python -m drive.score > "$work/summary.json"
python -m drive.score --failures > "$work/failures.jsonl"
python -m drive.controls > "$work/controls.json"
python -m drive.tails > "$work/tails.json"
python -m drive.value > "$work/value.json"
python -m drive.explore > "$work/explore.html"
for name in summary.json failures.jsonl controls.json tails.json value.json explore.html; do
  cmp "drive/results/$name" "$work/$name"
done
python -m unittest drive.test_policy drive.test_results
```

[branches.jsonl](results/branches.jsonl)每两行共用一个初态，原质量在前。case 是评测条件，estimates 各项依次为质量均值、减重概率。reading 是新测量，short 和 load 是两个旧读数。selected 是新控制选择。到达决策点时 prefix 记录分叉前分数和步数，否则记录共同终局。scores 含所有实测分支的整局成绩。未触发时四项相同。controls.jsonl 是三套完整对照在相同条件下从头运行的结果。failures.jsonl 保留所有未走满或输给原冲量后验选档的局，包括因两种选档之外的原因而提前停止的局。

## 完整闭环重跑

```bash
NPY_DISABLE_CPU_FEATURES=AVX512F python -m drive.regression > "$work/nominal.csv"
python -m drive.regression --known > "$work/known.jsonl"
cmp drive/results/nominal.csv "$work/nominal.csv"
cmp drive/results/known.jsonl "$work/known.jsonl"
python -m drive.contest drive/results/seed.txt "$work/panels"
cmp drive/results/branches.jsonl "$work/panels/branches.jsonl"
python -m drive.replay 1
python -m drive.replay > "$work/replay.txt"
cmp drive/results/replay.txt "$work/replay.txt"
python -m drive.controls --run > "$work/controls.jsonl"
cmp drive/results/controls.jsonl "$work/controls.jsonl"
```

重放命令的行号从 1 开始。对于单行，分别完整重跑 Cadence、四种估计器，验证分数和步数。无行号时检查协议中的重放集合。不同 CPU、库版本及浮点路径可导致闭环轨迹分离。仅从原始记录核验统计无需重跑仿真。静态图另需 Matplotlib 和 Noto Sans CJK JP 字体，运行 `python -m drive.plot` 和 `python -m drive.compare_plot`。历史拟合及搜索见[开发说明](development/README.md)。

## 门槛和独立复核

[门槛拟合](calibration.py)只读取历史轨迹的真实质量和四种估计器提供的概率。若要从头重建输入，按[开发说明](development/README.md)生成 data.npz 后执行以下命令，d 是该文件所在目录。

```bash
python -m drive.development.calibrate "$d" > "$work/probabilities.jsonl"
cmp drive/development/probabilities.jsonl "$work/probabilities.jsonl"
```

从已公开的历史读数与复核记录重算，沿用上面的 work 临时目录。

```bash
sha256sum -c --quiet drive/confirm.sha256
python -m drive.calibration > "$work/calibration.json"
cmp drive/results/calibration.json "$work/calibration.json"
python -m drive.confirm > "$work/confirm.json"
cmp drive/results/confirm.json "$work/confirm.json"
```

完整重跑另两组，仍然从第 0 步独立驾驶每个实际用到的反馈档位。

```bash
python -m drive.confirm drive/results/confirm-seed.txt "$work/confirm"
cmp drive/results/confirm.jsonl "$work/confirm/confirm.jsonl"
```
