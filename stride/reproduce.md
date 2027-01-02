# 复现 Stride

仓库根目录下运行。[冻结提交](https://github.com/chivee/ppl-heustic/commit/9c64fa5)包含[主协议](protocol.md)、代码、参数、攻击、正常环境与历史回归、密钥的 SHA-256 摘要。密钥在本地生成，运行结束后由评测进程导出。没有第三方托管。下面的重放命令使用公开密钥。

## 核验评分

Python 3.12 和 NumPy 2.2.6 即可重建汇总。评分程序核对冻结链、日志顺序、同一种子下的提案与选择。未接管的轨迹须与中位数对照完全相同。消融若没有触发对应分支，也须得到相同记录。

```bash
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
python3 -m stride.score > "$work/summary.json"
python3 -m stride.score --selections > "$work/selections.jsonl"
python3 -m stride.replay --failures > "$work/failures.jsonl"
python3 -m stride.diagnostic > "$work/diagnostic.json"
python3 -m stride.selection > "$work/selection.json"
for file in summary.json selections.jsonl failures.jsonl diagnostic.json selection.json; do
  cmp "stride/results/$file" "$work/$file"
done
python3 -m unittest stride.test_results
```

- search.jsonl 记录每个实际提案四个策略独立闭环的成绩。walker、raw、threshold、median5 分别为 Stride、原版、简单阈值和五次中位数。selections.jsonl 给出攻击者选中的行和路径，行号从 1 开始。failures.jsonl 仅列出达到预注册定义的可解反例，按行去重。
- trip 是首次跟踪步态的时刻，−1 表示没有切换。mixture 是启动期混合延迟动作的步数。blend 是质量融合步数，discount 和 conflict 是其中降权及大分歧修正的步数。进入步态控制后，融合仍在估计流程里计算，实际控制改用后验或中位数，posterior 是选用后验的步数。
- observations 取前四个随机提案。下标从 0 起。11 列依次为五次质量中位数、后验均值和标准差、起步抓地力、只读接触深度估计、起步俯仰偏差、跟踪偏差、延迟证据分数、噪声方差、滤波高度和相位最小匹配代价。相位未启用时最后一列为 −1。
- [诊断](diagnostic.py)只在评测端联结真值。时间 after100 和 after250 相对物理切换，未切换的条件从第 0 步算起。只统计当时仍存活者。俯仰误差以当帧注入量为准，包含随机噪声。延迟频率用此前已执行的所有指令计算，证据分数只统计可辨别的冲量。两者抽样机制不同。gated_mass 是离线按后验标准差 0.035 选择估计的误差，不代表每帧都用了该控制分支。
- ablation.jsonl 在每个种子的首个提案另跑六次。消融和[搜索预算](selection.py)只作描述。增减组件会同时改变随后的观测、估计和动作。主比较只使用完整策略与三个对照在实际获选点上的原始成绩。

## 从模拟器重跑

依照[环境说明](../inertia/reproduce.md#物理模拟与单局重放)安装 Gymnasium 1.2.3、MuJoCo 3.6.0、EnvPool 1.4.0 和评测依赖。以下路径适用于本仓库的云端环境。硬件和 NumPy 的浮点运算路径可能改变长轨迹。

```bash
py=/workspace/scratch/review/.venv/bin/python
audit=/workspace/scratch/review/hl-policy-audit
export PYTHONPATH="$PWD:$PWD/review:$audit/src"
export OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
"$py" -m unittest stride.test_policy
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m stride.regression > "$work/nominal.csv"
"$py" -m stride.regression --known > "$work/known.jsonl"
"$py" -m stride.history > "$work/history.json"
for file in nominal.csv known.jsonl history.json; do
  cmp "stride/results/$file" "$work/$file"
done
"$py" -m stride.replay --line 1
"$py" -m stride.replay
"$py" -m stride.replay --all-selected
"$py" -m stride.contest stride/results/seed.txt "$work/blind"
cmp stride/results/search.jsonl "$work/blind/search.jsonl"
cmp stride/results/ablation.jsonl "$work/blind/ablation.jsonl"
```

[开发记录](development/README.md)提供完整的仿真、参数辨识和搜索命令。图表用系统 Python、Matplotlib 和 Noto CJK 字体，通过 `/usr/bin/python3 -m stride.plot` 生成。

## 主试验揭晓后的诊断

[分支分析](aftermath.py)选中专攻中位数的 288 个点和所有获选的可解反例，按搜索行号去重。六个消融各自从原始初态重跑。若与预注册的首个提案重合，要求与先前记录完全相同。消融的结果不重新参与攻击者的选择。

[上限计算](bound.py)把攻击路径固定为原始记录。对专攻每个对照的路径，先算每个提案下 Stride 和中位数各自相对该对照的分差，再逐点取较高者，最后在每条路径取最小分差。若要求在看扰动之前就选定整条路径用哪个策略，则先取各自的最小值再取较大者。两者都使用了测试回报，只作离线解释。

```bash
"$py" -m stride.aftermath --simulate > "$work/posthoc.jsonl"
"$py" -m stride.aftermath > "$work/posthoc.json"
"$py" -m stride.bound > "$work/bound.json"
for file in posthoc.jsonl posthoc.json bound.json; do
  cmp "stride/results/$file" "$work/$file"
done
```

新增的 [LoadGuard](development/guard.py) 是看到本次结果后开发的原型。行号为正的样本来自本轮搜索日志，负数的绝对值为旧例行号，均从 1 开始。正常环境单独复跑。开发统计在物理环境下执行，检查未切换时与相应控制器的原始轨迹一致。用过的案例不再充当盲测。

```bash
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m stride.development.guard --nominal > "$work/guard.csv"
"$py" -m stride.development.guard --simulate > "$work/guard.jsonl"
"$py" -m stride.development.guard > "$work/guard.json"
for file in guard.csv guard.jsonl guard.json; do
  cmp "stride/results/$file" "$work/$file"
done
```
