# 复现配对干预

按 [Stride 的环境说明](../stride/reproduce.md)配置 Python。在仓库根目录运行。仅统计需要 Python 3.12、NumPy 2.2.6。运行仿真需要相同的 Gymnasium、MuJoCo、EnvPool 和评测依赖。

## 从五次中位数轨迹建立估计器

[训练程序](train.py)复用[历史轨迹缓存](../rescue/development/streams.py)。保留训练面板全部 traction、其余按原序号每三局取一局，加上 carry 面板。取第 405、459、579、699、819、939 步和此前共 160 帧，忽略早停后不存在的时刻及平均估计方差开方超过或等于 0.012 的窗口。共 1387 个窗口，其中同一轨迹内的窗口可能重叠。第 0、1 列是仿真器诊断，未放入估计器。

[特征计算](model.py)使用滤波高度和角度、公开速度、短窗口质量与噪声估计。脚底近地时的滑动、穿入深度和姿态是直接特征。另用人体分段质量计算相对躯干的质心位置，以 2、4、7 帧为间隔，估计整体动量变化和横竖分量之比。这里各肢体质量按相同比例变化，质心位置不受整体比例影响。逆推时仍会受速度截断和姿态偏差影响。

113 个特征按训练集标准化，用岭系数 25 的最小二乘把它们投影成一个摩擦读数。根据真实摩擦倍数，以 0.92 和 1.08 分割低、普通、高三组。在每组内用所拟合读数的均值和标准差作为自由度 5 的 Student t 分布位置与尺度。先验为四分之一、二分之一、四分之一。三档概率由似然和先验相乘后归一化，估计值为各档物理均值的加权平均。这些概率依赖模型和训练分布，不能直接视为校准好的频率。

```bash
py=/workspace/scratch/review/.venv/bin/python
audit=/workspace/scratch/review/hl-policy-audit
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/review:$audit/src"
cache=$(mktemp -d)
"$py" -m rescue.development.streams "$cache" --train
"$py" -m rescue.development.streams "$cache"
"$py" -m sole.train "$cache"
cmp "$cache/model.npz" sole/model.npz
```

## 动作与回归

开发期试过参考步态上的周期指令、不同反馈强度、身体姿态偏置、多个超前量和速度目标。最终选择 0.42 帧和 0.45 米每秒两个改变量，并从[历史案例](results/development.jsonl)人工选用高摩擦概率 0.60 的阈值。曾有一个仅检查最近噪声的版本使旧延迟反例在第 594 步结束，因此最终保留早期延迟证据。历史案例参与了选型。归档脚本对两项入选改动从头独立执行，另重跑保持原策略和自适应两种分支，检查自适应与所选分支完全相同。

```bash
work=$(mktemp -d)
"$py" -m unittest sole.test_study
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m sole.history > "$work/nominal.csv"
"$py" -m sole.history --known > "$work/known.jsonl"
"$py" -m sole.history --development > "$work/development.jsonl"
for file in nominal.csv known.jsonl development.jsonl; do
  cmp "sole/results/$file" "$work/$file"
done
```

## 新样本与评分

[日志](results/trials.jsonl)每行保留同一个种子和条件下的七次独立执行。probe 为第 405 步的估计，缺失代表已经终止。belief 为低、普通、高三档概率。short 和 posterior 是同一轨迹上对质量的两个估计。pitch 和 initial 是跟踪与起步俯仰偏差，与注入的系统偏差比较，未包含背景白噪声。choice 表示实际执行的动作方案。固定速度和固定超前量两个策略也保留共同的安全条件。

[统计程序](score.py)先核对冻结摘要、提案与顺序，再核验结果字段和控制分支。默认重放两个摩擦方向各自首个初态的全部组合，加上 `--all` 可重放全部组合。使用公开的本地密钥可从头重建全部提案与日志。

```bash
"$py" -m sole.score > "$work/summary.json"
cmp sole/results/summary.json "$work/summary.json"
"$py" -m unittest sole.test_results
"$py" -m sole.replay
"$py" -m sole.study sole/results/seed.txt "$work/blind"
cmp sole/results/trials.jsonl "$work/blind/trials.jsonl"
```

揭晓后的[敏感性检查](diagnostic.py)仅复用原始记录。对两种质量估计及从 0 至 0.07 的八个俯仰门槛逐一计分，同时报告剔除收益最大的一个或三个种子后的差值。

```bash
"$py" -m sole.diagnostic > "$work/diagnostic.json"
cmp sole/results/diagnostic.json "$work/diagnostic.json"
```
