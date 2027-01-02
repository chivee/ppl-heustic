# Balance 的验证与重放

[冻结提交](https://github.com/chivee/ppl-heustic/commit/e577f56)发布后才启动攻击。密钥由本地评测进程在所有搜索和首提案消融完成后导出，没有第三方见证。以下命令在仓库根目录运行。

## 用原始记录重建统计

使用 Python 3.12 和 NumPy 2.2.6。先核验冻结链和公开密钥，重建每个目标所走的提案路径，逐条检查保留的初态、扰动和选择顺序。所有获选回报直接取自搜索记录。

```bash
export OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
python -m balance.score > "$work/summary.json"
python -m balance.score --selections > "$work/selections.jsonl"
python -m balance.replay --failures > "$work/failures.jsonl"
python -m balance.analysis > "$work/analysis.json"
for file in summary.json selections.jsonl failures.jsonl analysis.json; do
  cmp "balance/results/$file" "$work/$file"
done
python -m unittest balance.test_results
```

## 从公开观测重跑

按[实验环境说明](../inertia/reproduce.md)准备 Gymnasium 1.2.3、MuJoCo 3.6.0、EnvPool 1.4.0 和评测库。下面使用本项目云端环境的路径。硬件或浮点运算差异可能随闭环控制放大。

```bash
py=/workspace/scratch/review/.venv/bin/python
audit=/workspace/scratch/review/hl-policy-audit
export PYTHONPATH="$PWD:$PWD/review:$audit/src"
export OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
"$py" -m unittest balance.test_policy balance.test_results
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m balance.regression > "$work/nominal.csv"
"$py" -m balance.regression --known > "$work/known.jsonl"
cmp "$work/nominal.csv" balance/results/nominal.csv
cmp "$work/known.jsonl" balance/results/known.jsonl
"$py" -m balance.replay --line 1
"$py" -m balance.replay --all-selected
"$py" -m balance.contest balance/results/seed.txt "$work/blind"
for file in search.jsonl ablation.jsonl; do
  cmp "$work/blind/$file" "balance/results/$file"
done
```

单独运行 `python -m balance.replay` 只重放可解反例。重放使用给定行号对应的原始提案。程序核对四种方法的回报、长度和候选记录的遥测，不比较未保存的逐步状态。

## 字段与解释

- [原始搜索](results/search.jsonl)每行含一组提案参数和四个独立闭环的结果。目标与搜索行号见[获选记录](results/selections.jsonl)。行号从 1 开始，步数索引从 0 开始。
- 候选名为 `walker`。若 `trip` 为 210，表示采用相位反馈。−1 表示始终沿用短窗口策略和可能的短时恢复。`posterior` 只统计步态分支采用质量后验的步数。`events` 至多一条，依次记首次动作步、程序编号和风险分数。编号 14、15 用提前预警模型。首次越界后若选择不干预，`declined` 为真，该局不再检查。步态接管后监测停止。
- `contact` 在采用相位反馈且存活至第 405 步时记录摩擦均值和低、中、高三个权重。`choice` 对应维持、提速或缩短预测超前量。主动分支的估计精度不能代表全部轨迹。
- `observations` 沿用 [Stride 记录格式](../stride/reproduce.md)。在初始四个提案上，从同一条候选轨迹记录质量中位数、均值、标准差、起步抓地力、只读接触深度估计、起步和跟踪俯仰修正、延迟证据、噪声方差、估计高度和相位匹配误差。评测端事后联结真值。俯仰误差包括随机噪声。
- [分析](analysis.py)按实际采取的动作分组，并在同一预算路径内重新选出各个前缀中的最差点。恢复前的轨迹与中位数完全相同，因此用中位数剩余步数描述报警提前量。分支比较是描述性的。只有首个提案上执行过[完整消融](results/ablation.jsonl)，仅用这些轨迹分离各决策的贡献。

[建模与优化](development/README.md)给出开发数据和动作搜索的复现命令。由缓存的历史观测重新拟合、仿真和搜索，已核对两套密度、两组优化中心和部署动作文件逐字节相同。

## 固定路径上的补充检验

[摩擦与动作](decisions.md)的设计和代码在主搜索期间、揭晓前另行提交。[恢复时机](veto.py)在看到结果后开发。前者在专攻中位数的整条路径上比较第 406 步以后的备选动作，后者在六种目标各自的路径内重排。都没有生成新的攻击路径。

```bash
"$py" -m balance.options --simulate > "$work/alternatives.jsonl"
"$py" -m balance.options > "$work/options.json"
"$py" -m balance.veto --simulate > "$work/veto_replay.jsonl"
"$py" -m balance.veto > "$work/veto.json"
for file in alternatives.jsonl options.json veto_replay.jsonl veto.json; do
  cmp "balance/results/$file" "$work/$file"
done
```

统计程序从仓库的已发布重放日志读取各条结果。图表用系统 Python、Matplotlib 与 Noto CJK 字体，在仓库根目录运行 `/usr/bin/python3 -m balance.plot`。

## 仿真、实际短期效果与最终回报

另需 g++ 和 OpenMP。以下诊断在主试验揭晓后设计，复用冻结的开发模拟器和同一组控制参数。

```bash
"$py" -m balance.forecast --simulate > "$work/forecasts.jsonl"
"$py" -m balance.forecast > "$work/forecast.json"
"$py" -m balance.example > "$work/example.csv"
for file in forecasts.jsonl forecast.json example.csv; do
  cmp "balance/results/$file" "$work/$file"
done
```

[短期配对记录](results/forecasts.jsonl)中的 predicted 和 executed 各含两行，顺序为沿用中位数、执行恢复。每行两项为报警后窗口内的原始回报和执行步数。预测使用准确的报警前状态与外部扰动，控制计算仍是开发模拟器的近似版本。由此评估模拟器和目标函数，不能由此推算仅看公开观测时的预测精度。示例的高度和俯仰是评测端保存的干扰前观测。

主试验记录包括 3988 个搜索点与 288 组消融。复核时逐一重跑了六个目标去重后的全部 878 个获选点，记录一致。补充分析的统计检验可用 `python -m unittest balance.test_results` 一起重建。
