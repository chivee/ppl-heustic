# 核验与复现

先在仓库根目录执行。控制器、参数、运行代码、旧例、正常回归、[试验方案](protocol.md)和密钥摘要已于[冻结提交](https://github.com/chivee/ppl-heustic/commit/a034ca5)公开。密钥由本地系统随机生成。评测程序完成全部搜索和消融后才导出成绩。密钥摘要能核实生成器输入，本实验没有第三方保管密钥。

## 从日志重建

只需 Python 3.12、NumPy 2.2.6。[评分程序](score.py)逐轮复算攻击路径、提案、分组、预算、平分时的选择和同种子配对。检查冻结链、无接管时与中位数对照的逐局相等、消融分支未生效时的逐项相等。置信区间沿用 [paired 函数](../causes/score.py)，按族重采样同一种子的完整 18 项差值。

```bash
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
python3 -m rescue.score > "$work/summary.json"
python3 -m rescue.score --selections > "$work/selections.jsonl"
python3 -m rescue.replay --failures > "$work/failures.jsonl"
python3 -m rescue.diagnostic > "$work/diagnostic.json"
for file in summary.json selections.jsonl failures.jsonl diagnostic.json; do
  cmp "rescue/results/$file" "$work/$file"
done
```

[search.jsonl](results/search.jsonl) 保留所有四种策略实际执行的成绩。每个[获选点](results/selections.jsonl)附有指向原始日志的八个行号，首行为 1。不同目标共享的提案可重复入选。早停和异常低分原样保留。[可解反例](results/failures.jsonl)只列符合预设步数与分数门槛的获选点，按原始行号去重。

- walker 是此次候选，median5 为五次滚动中位数，raw 为 HL 原版，threshold 为简单阈值。score 是未归一化的总回报。steps 是实际步数。
- blend、reduce 为质量融合和缩小扭矩偏离的步数。grip 是融合中降权至 0.45 的步数，包括早期噪声触发的降权。alert 是首次超过风险阈值的时间，peak 是截止该时刻或回合结束前的最高风险值。first 为首次启用任一动作分支的时刻，裁剪后指令可能未变。时间从 0 开始，缺失为 −1。
- [消融](results/ablation.jsonl)取每个种子首个提案。每项差值按 12 族分层，用 default_rng(4301) 依次抽取 20000 组 24 个种子索引。2.5% 和 97.5% 分位数为额外的描述性配对区间，不纳入主检验。

## 重新执行控制器

按[物理环境说明](../inertia/reproduce.md#物理模拟与单局重放)安装 Gymnasium 1.2.3、MuJoCo 3.6.0、EnvPool 1.4.0 和评测依赖。云环境中可直接使用以下路径。CPU 与浮点运算顺序可能影响长轨迹，正常环境回归与上轮沿用相同的 NumPy 设置。

```bash
py=/workspace/scratch/review/.venv/bin/python
audit=/workspace/scratch/review/hl-policy-audit
export PYTHONPATH="$PWD:$PWD/review:$audit/src"
export OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
"$py" -m unittest rescue.test_study
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m rescue.known > "$work/nominal.csv"
"$py" -m rescue.known --known > "$work/known.jsonl"
"$py" -m rescue.measure --known > "$work/measure_known.jsonl"
"$py" -m rescue.measure > "$work/measurements.jsonl"
for file in nominal.csv known.jsonl measure_known.jsonl measurements.jsonl; do
  cmp "rescue/results/$file" "$work/$file"
done
"$py" -m rescue.replay --line 1
"$py" -m rescue.replay
"$py" -m rescue.replay --all-selected
"$py" -m rescue.contest rescue/results/seed.txt "$work/blind"
cmp rescue/results/search.jsonl "$work/blind/search.jsonl"
cmp rescue/results/ablation.jsonl "$work/blind/ablation.jsonl"
```

[开发说明](development/README.md)给出从历史轨迹重建风险模型和恢复指令的命令。

## 同轨迹诊断

[记录程序](measure.py)在中位数对照上附加只读估计。每帧先计算候选的拟议缩放，再恢复中位数的缩放，关闭恢复动作。检查回报、步数与原中位数记录完全相同，首次拟干预时间与候选原日志相同。记录范围为前四个初始提案与专攻中位数选中的点的并集，按搜索日志顺序去重。每个种子首个提案还核对了关闭质量修正分支的触发时刻和峰值。

[诊断统计](diagnostic.py)用模拟器端的物理倍数和该帧实际注入的传感器误差作参照。均值上下两倍标准差的覆盖率按有效样本统计。constant 是控制器沿用的起步俯仰偏差，tracking 是只读的旧版跳变估计。二者都与当帧误差比较，包含随机噪声。摩擦为起步估计，在第 104 步之后保持不变。固定时刻仅统计尚未终止的轨迹。

首次修正时，把质量倍数的 0.82 次方当作物理缩放参考。这只是控制律的近似，未必对应最优动作。按是否接近该参考分组后的整局回报差含后续所有动作的影响，属于观察性分析。折腿预警在中位数轨迹上检查，使用与开发一致的提前 11 至 29 步窗口。实测的恢复动作效果另用 no_mass 与中位数成对比较。

[搜索次数分析](selection.py)逐一取已记录攻击路径的前 1 至 8 个点，按各自对照的最大领先分差重新选择。图表用系统 Python、Matplotlib 和 Noto CJK 字体生成。下图的变化只是同一路径上的描述，不另作八次独立检验。

```bash
python3 -m rescue.selection > "$work/selection.json"
cmp rescue/results/selection.json "$work/selection.json"
/usr/bin/python3 -m rescue.plot
python3 -m unittest rescue.test_results
```

补充的[步态过渡试验](../glide/README.md)使用另一份密钥，沿用旧开发数据。它不参与此次评分。

## 揭晓后的追加检查

只在已选中的中位数攻击点和全部可解反例上重跑两种消融，二者各自从初态控制。复用先前单点搜索结果只用于核验。没有用消融结果替换原始分数，也没有把攻击者改为专攻消融策略。另对同一批固定的候选路径，计算事后逐点取候选和中位数中较高分、再在路径内取最差差值的上界。它只适用于已看过的提案和这两条完整轨迹之间的选择。

```bash
"$py" -m rescue.aftermath --simulate > "$work/posthoc.jsonl"
cmp rescue/results/posthoc.jsonl "$work/posthoc.jsonl"
python3 -m rescue.aftermath > "$work/posthoc.json"
cmp rescue/results/posthoc.json "$work/posthoc.json"
```
