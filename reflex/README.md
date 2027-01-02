# 稀疏的恢复动作能经受针对自己的攻击吗？

[冻结方案](protocol.md) · [控制逻辑](../rescue/policy.py) · [运行和评分](study.py) · [原始搜索](results/search.jsonl) · [获选行号与分组](results/summary.json)

**未筛选时平均多得 34.4 分，专门攻击后平均少得 27.4 分。** 96 条路径中，每条都至少出现过一次候选与中位数完全同分。攻击者因此总能选出让候选无法获胜的提案。

## 为什么必须重新搜索

在 [Rescue 的首提案消融](../rescue/README.md)里，只启用姿态恢复的 no_mass 分支平均领先五次中位数 43.6 分。用完整候选被攻击后选出的 288 条轨迹做事后对照，no_mass 平均只落后 4.4 分。这些提案是针对完整候选找出的，对稀疏介入的分支未必同样困难。

这次直接使用已冻结的 [no_mass 分支](../rescue/contest.py)。保留五次滚动中位数的质量缩放和姿态滤波，长期质量后验只读。当指定步态相位的风险分数超过 0.54，才改变接下来的 13 步控制。每局最多一次。该策略读公开观测、步数及本局记忆，使用与主实验完全相同的分布、阈值、恢复增益和 HL 约束。

## 96 个新种子，12 类扰动

每类 8 个种子。同一初态先看四个随机扰动提案，再围绕中位数领先最多的点做两轮变异，每轮两个点。最终选八次里中位数领先最多的点，平手取先。单独的[原版和阈值评测](results/controls.jsonl)只在获选点上执行。共 1728 局，不含回归和重放。获选点上全部四种方法的记录重放一致。

| 样本 | 恢复变体 | 中位数 5 | 差值与 95% 区间 | 胜 / 平 / 负 | 走满，候选 / 中位数 |
|---|---:|---:|---|---|---|
| 初始提案 384 个 | 6457.8 | 6423.4 | +34.4 [10.0, 62.5] | 35 / 338 / 11 | 329 / 324 |
| 获选点 96 个 | 6262.7 | 6290.2 | −27.4 [−65.9, −3.2] | 0 / 79 / 17 | 75 / 75 |

唯一主检验是获选点上的配对回报差，区间完全低于零。初始提案先按种子平均，区间只作描述。获选点上原版平均 3457.2 分、简单阈值 3838.2 分。这里没有专攻这两个对照，不能替代主实验的六目标验收。每类只有八个种子，分组均值和尾部损失都对个别样本敏感。

### 怎样输掉的

初始提案中有 46 局触发恢复，35 局得分提高。最终获选点中有 17 局触发，全部回报降低。双方都走满 75 局，具体早停轨迹却不同。如下两局合计占候选净损失的 83.6%。

| 原始日志行 | 种子 | 扰动 | 首次预警步 | 候选步数 | 中位数步数 | 回报差 |
|---:|---:|---|---:|---:|---:|---:|
| 63 | 11225554878 | 动作延迟 | 663 | 764 | 1000 | −1701.0 |
| 257 | 11425225070 | 分段延迟 | 442 | 626 | 706 | −500.4 |

若对每条已搜出的路径都能选择一个未介入的提案，即使把全部错误介入改成不介入，最差分差也只能达到零。这个结论限于同一批提案和完整轨迹的事后选择。后续需要同时改变稳定状态下的控制和延迟下的救援，不能把降低触发频率当作达到严格领先的充分条件。

[正常 256 局](results/nominal.csv)与原版逐局相同。[旧十例](results/known.jsonl)只有四局走满。旧四例里，前两条延迟反例从 650、676 步变成 653、688 步，另两例与中位数相同。关闭质量后验对控制的影响不能保留完整候选的旧例表现。

## 复现

[冻结提交](https://github.com/chivee/ppl-heustic/commit/446f774)先公开代码、协议与随机密钥摘要。密钥本地生成，无第三方托管。按[环境说明](../rescue/reproduce.md)设置路径。日志重建仅需 NumPy。

```bash
work=$(mktemp -d)
python3 -m reflex.study > "$work/summary.json"
cmp reflex/results/summary.json "$work/summary.json"
python3 -m unittest reflex.test_study
"$py" -m reflex.study --replay
"$py" -m reflex.study --key reflex/results/seed.txt --output "$work/full"
for f in search.jsonl controls.jsonl; do
  cmp "reflex/results/$f" "$work/full/$f"
done
"$py" -m reflex.regression --known > "$work/known.jsonl"
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m reflex.regression > "$work/nominal.csv"
cmp reflex/results/known.jsonl "$work/known.jsonl"
cmp reflex/results/nominal.csv "$work/nominal.csv"
```
