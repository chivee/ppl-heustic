# 接触深度复测的审计

[冻结提交](https://github.com/chivee/ppl-heustic/commit/18bfbc8)包含控制器、生成器、统计脚本、密钥承诺和协议。完整协议见 [protocol.md](protocol.md)。这个实验的抽样和正式主动攻击独立。下面的命令从仓库根目录执行。

## 核对数据

需要 Python 3.12 和 NumPy 2.2.6。分别检查各轮冻结文件摘要和本次种子承诺，再按密钥重建所有条件。每个条件都要有六种回报，并校验观测时刻和额外接管步数。两种新控制器均要求在未触发时精确复现 walker 回报和步数。

```bash
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
python3 -m pressure.score > "$work/summary.json"
cmp pressure/results/summary.json "$work/summary.json"
```

[逐局记录](results/trials.jsonl)中的 spec 包含种子、扰动和参考时刻。rows 保存控制器的回报、步数和额外诊断。walker.estimates 每个数组依次是制动冲量指标与接触深度估计，两者由同一条 walker 轨迹生成。last 是终止前最后一次决策。applied 统计额外允许使用原步态的步数，部分步数可能与第一轮控制器本来就会恢复原步态的时段重叠。

## 重放物理环境

按[安装步骤](../causes/reproduce.md#在模拟器中重放)设置 py、work、PYTHONPATH、OPENBLAS_NUM_THREADS。关闭 AVX512F 只用于正常回归，以匹配原始记录使用的浮点顺序。

```bash
"$py" -m unittest pressure.test_study
"$py" -m pressure.known --known > "$work/known.jsonl"
cmp pressure/results/known.jsonl "$work/known.jsonl"
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m pressure.known > "$work/nominal.csv"
cmp pressure/results/nominal.csv "$work/nominal.csv"
cmp causes/results/nominal.csv "$work/nominal.csv"
"$py" -m pressure.study pressure/results/seed.txt "$work/pressure"
cmp pressure/results/trials.jsonl "$work/pressure/trials.jsonl"
```

开发比较了速度积分、地面附近足端速度、不同时间跨度的质心冲量、最低点和接触时长的分位数。人工筛选使用三批开发条件，每批 48 局，各有 16 局减重、16 局摩擦变化、16 局叠加扰动。先计算足端信号与物理倍数的关联，再尝试在第 300 步后允许切换。较早的时段步态尚未稳定，这个规则会频繁把正常启动判为低摩擦。于是根据时段修正早期参考值，并推迟到第 380 步才允许额外接管。不同时间、指标和动作选择尝试没有完整存档。它们只用于开发。
