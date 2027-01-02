# 质量后验能否阻止不合适的步态切换？

[控制器](../stride/development/guard.py) · [预注册](protocol.md) · [攻击程序](study.py) · [原始记录](results/search.jsonl) · [统计与获选行号](results/summary.json)

**未筛选提案上，LoadGuard 比五次中位数平均高 314 分。专挑中位数领先最多的轨迹后，平均低 950 分，0 胜、12 平、20 负。** 六项校正比较通过两项，分别是对 HL 原版和简单阈值。

这是在 Stride 揭晓后新冻结的一项单独试验，只测质量、摩擦和强噪声叠加的 traction。每个初态只有一个攻击目标。结论不能外推到全部十二个扰动族或六种攻击目标。

## 决策时能看到什么

Stride 从第 265 步起可能切换到参考步态。较重的机体在强噪声下更容易在切换后失稳。LoadGuard 在第 250 步检查质量后验，均值超过 1.05 就一直沿用启动控制，否则照常执行 Stride。它只使用公开观测和本局历史。对照之一在相同时间、用相同阈值检查五次中位数。这只替换一次切换判断，和全程使用五次中位数控制是两个不同对照。

在 [开发回放](../stride/results/guard.json)中，41 个已知反例有 12 个恢复到至少 900 步和 4000 分。原先的 19 例仍然走满，[正常 256 局](../stride/results/guard.csv)成绩与原版逐局保持一致。开发结果不进入新检验。

## 32 个新初态，各自八选一

[冻结提交](https://github.com/chivee/ppl-heustic/commit/391ca84)公开了代码、候选、回归结果、协议和本地密钥摘要。每个初态先抽四个随机提案，再围绕中位数相对 LoadGuard 领先最多的参数变异两轮，每轮两个点。7 种策略分别控制，全部 256 个提案共 1792 局。保持原种子和扰动，重跑全部 32 个获选点的 224 局，记录精确相同。

|策略|前四个提案均分|走满 / 128|获选点均分|走满 / 32|LoadGuard 减该策略的均分差及校正区间|
|---|---:|---:|---:|---:|---:|
|HL 原版|2525|9|2313|0|+2895 [1513, 4082]|
|简单阈值|3029|18|2888|5|+2320 [809, 3658]|
|五次中位数|5975|86|6157|28|−950 [−1731, −312]|
|Stride|6000|95|4897|15|+311 [−10, 756]|
|始终保持启动控制|6006|89|5967|26|−759 [−1427, −210]|
|用中位数决定是否切换|6235|103|5324|20|−116 [−461, 0]|
|LoadGuard|6288|106|5208|19|—|

获选点中 31 局走到了决策时刻。质量后验的平均绝对误差为 0.0146，短窗口为 0.0257。在真实质量超过 1.05 的 15 局中，后验识别了 11 局，另有一次误报。该组的平均回报从 Stride 的 4508 提高到 5175，仍低于五次中位数的 5801。

两个选择规则的回报仅在两局不同。第 243 行真实质量为 1.089，后验均值 1.012、标准差 0.041，中位数 1.088。后验允许切换，得到 2874 分。中位数保留启动控制，得到 6529 分。第 127 行真实值 1.032，后验为 1.052，恰好越过门槛，损失约 62 分。平均估计误差较小，仍可能在代价最高的时刻判断错误。

## 更精确的分类还剩多少空间

[揭晓后的分支检查](results/diagnostic.json)直接复用两种完整动作的实际回报。用真实质量作切换决定，获选点均分为 5503。即使预知两条轨迹的得分，每局选高分，也只能达到 6004，仍低于中位数的 6157。再沿同一批提案重新选择这个上界相对中位数最差的点，结果为 0 胜、25 平、7 负，平均差 −179 分。

这个上界只适用于第 250 步二选一且整局保持决定的两种动作，不限制重新设计的控制器。
[重新排序](results/diagnostic.json)后，两个分支都输给中位数的七个点在第 9、17、51、66、169、109、188 行。其中六个点至少有一个分支走满，和中位数的差距都小于 80 分。第 109 行一局就占重新排序后总亏分的 95.6%。这个比例只适用于上界重新排序，不能拿来解释原始获选点的 950 分差距。

### 第 250 步才判断，可能已经来不及

[决策前早停的两局重放](results/early.json)显示，第 109 行种子 13460672299 的质量为 0.948 倍，摩擦为 1.312 倍。第 104 步质量后验均值 0.951、标准差 0.011，比五次中位数的 0.913 更接近真值。Stride 在起步期间有 72 步融合了后验，最终第 223 步结束，得到 791 分。把质量补偿改用短窗口中位数，其他模块保留，同一初态走满 1000 步，得到 6620 分。全程使用五次中位数控制得 6272 分，两者的后续控制不同。

第 173 行没有触发上述融合。全部六项消融和中位数都在第 174 步终止，得到 404 分。两局是揭晓后选出的诊断，未用它们重新评分。

## 复现

在仓库根目录使用 [Stride 的同一环境](../stride/reproduce.md)。统计只需 Python 3.12 和 NumPy 2.2.6。冻结程序的汇总含有 NumPy 整数，直接打印时标准 JSON 编码器会报错。[评分入口](score.py)将这些整数转换为 Python 整数，保留原始冻结代码、搜索记录和统计值。单元测试核对导出文件与冻结程序返回的数据相同。

```bash
py=/workspace/scratch/review/.venv/bin/python
audit=/workspace/scratch/review/hl-policy-audit
export PYTHONPATH="$PWD:$PWD/review:$audit/src"
export OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
"$py" -m loadguard.score > "$work/summary.json"
"$py" -m loadguard.explain > "$work/diagnostic.json"
"$py" -m loadguard.early > "$work/early.json"
cmp loadguard/results/early.json "$work/early.json"
cmp loadguard/results/summary.json "$work/summary.json"
cmp loadguard/results/diagnostic.json "$work/diagnostic.json"
"$py" -m unittest loadguard.test_study
"$py" -m loadguard.study --replay
"$py" -m loadguard.study --key loadguard/results/seed.txt --output "$work/blind"
cmp loadguard/results/search.jsonl "$work/blind/search.jsonl"
```
