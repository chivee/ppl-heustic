# 联合校正的开发与复现

[冻结提交](https://github.com/chivee/ppl-heustic/commit/762ada9)包含控制器、攻击、回归、评分、协议和密钥承诺。独立生成新种子，两次实验之间不共享初态。实验方自行保管密钥。

## 开发

在[上一轮获选的 72 个点](../carry/results/summary.json)上，比较去掉轻载缩放、去掉联合偏差扣除和完整方案。提前判断可以用较快步态的条件，与被比较的两个分支共同开发。三个方案均沿用 Smooth 的后备动作。NoScale 只取消较快步态中的 0.16 次方缩放。NoCorrection 只在该步态中取消扣除偏差。参数与门槛为启发式选择。开发重放的代码在冻结后整理。

| 开发，均分 / 走满 | Smooth | NoScale | NoCorrection | Joint |
|---|---:|---:|---:|---:|
| 减重 | 6636 / 18 | 7120 / 20 | 7178 / 20 | 7188 / 21 |
| 只改摩擦 | 6529 / 19 | 7337 / 24 | 7324 / 24 | 7337 / 24 |
| 减重、摩擦及偏差叠加 | 4483 / 3 | 5894 / 13 | 4641 / 8 | 5943 / 12 |
| 合计 | 5883 / 40 | 6784 / 57 | 6381 / 52 | 6823 / 57 |

这些点专挑 Smooth 表现较差的情况，不能据此推断 Joint 遇到同等力度的攻击时会怎样。[逐点重放数据](results/development.jsonl)与新盲测分别存储。

## 冻结攻击的校验

[搜索引擎](../carry/study.py)只用两项回报来决定变异方向和排名。为复用完全一致的搜索流程，[适配程序](study.py)把 Joint 分数传入旧搜索器的 smooth 字段。原始记录保留实际名称。没有使用上一轮得分。[评分程序](score.py)按公开密钥再生全部点，独立核对各自的获选行及每个种子的八条记录。所有路径都用原始搜索日志计分。

每一行 [search.jsonl](results/search.jsonl) 对应一个条件和五个方法。steps 是实际步数，score 是回报。uses 统计较快步态的使用次数，before 和 after 分别是这些帧上叠加的读数误差、扣除估计的偏差后的绝对误差之和，依次为高度和俯仰角。在 NoCorrection 里，after 仅作旁观诊断。每个方法使用自身的轨迹，帧数不同。[统计文件](results/summary.json)分别列出获选点与四个初始点。初始比较按种子内的四个点先求平均。

在仓库根目录执行。仅重新评分和核对结果需要 Python 3.12 与 NumPy 2.2.6。

```bash
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
python3 -m joint.score > "$work/summary.json"
cmp joint/results/summary.json "$work/summary.json"
python3 -m unittest joint.test_results
```

## 模拟器重放

依照[环境说明](../causes/reproduce.md#在模拟器中重放)设置 py、work、PYTHONPATH 和 OPENBLAS_NUM_THREADS。只在官方正常回归中禁用 AVX512F。重放结果只用于核验。

```bash
"$py" -m unittest joint.test_study joint.test_results
"$py" -m joint.known --known > "$work/known.jsonl"
cmp joint/results/known.jsonl "$work/known.jsonl"
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m joint.known > "$work/nominal.csv"
cmp causes/results/nominal.csv "$work/nominal.csv"
"$py" -m joint.development > "$work/development.jsonl"
cmp joint/results/development.jsonl "$work/development.jsonl"
"$py" -m joint.score --replay > "$work/replay.json"
cmp joint/results/summary.json "$work/replay.json"
"$py" -m joint.windows > "$work/windows.json"
cmp joint/results/windows.json "$work/windows.json"
"$py" -m joint.study joint/results/seed.txt "$work/rebuild"
cmp joint/results/search.jsonl "$work/rebuild/search.jsonl"
```

[分时诊断](windows.py)在冻结后另加。重放全部获选点并核对五个控制器的全部原记录。只对叠加扰动条件，按偏差起点前 40 步、前 10 步偏差、余下 150 步偏差、结束后 10 步和随后 40 步汇总。实际进入较快步态且仍存活时才计入。每条记录依次为偏差概率、高度及俯仰角原始绝对误差、两者校正后绝对误差。时刻、扰动类型和真实误差只在控制器给出动作后由评测端使用。该项诊断不改变主检验。

## 揭晓后单通道实验

[干预程序](ablation.py)在已公开的 72 个获选点重跑三种变体，分别只扣除高度、只扣除角度或把反馈中的两个偏差限制在 ±0.07 米和 ±0.09 弧度。上限也影响后续递推。每个变体独立驾驶，没有重新攻击。原始 [ablation.jsonl](results/ablation.jsonl) 各行与获选点顺序一致。

```bash
"$py" -m joint.ablation > "$work/ablation.jsonl"
cmp joint/results/ablation.jsonl "$work/ablation.jsonl"
```
