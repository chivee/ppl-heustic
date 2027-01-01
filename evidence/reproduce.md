# 可靠测量加速更新的复测

[冻结程序和协议](https://github.com/chivee/ppl-heustic/commit/3da8450)先公开，再执行测试。统计脚本与单元测试于揭晓前提交在本地 `bbabc42`。所有命令从仓库根目录执行。只核对数据需要 Python 和 NumPy。

```bash
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
python3 -m evidence.score > "$work/summary.json"
cmp evidence/results/summary.json "$work/summary.json"
```

程序先检查三轮代码与参数摘要，再比对密钥承诺、种子、条件、真实质量、轨迹长度和观测时间戳。四项比较的重采样遵循[冻结协议](protocol.md)。[trials.jsonl](results/trials.jsonl) 每行一个初态，包含四个控制器各自的结果。reference 的 measurements 来自在该轨迹上旁观的 Quick、v0.5.0 和中位数 5。后缀 sd 是概率模型的后验标准差。键 last 表示最后一次观测，其他数字键是相对起步或变化时刻的步数。

物理重放请按[安装说明](../inertia/reproduce.md)准备环境，设置 py、work、PYTHONPATH 和 OPENBLAS_NUM_THREADS。与正式主动攻击测试使用相同版本的模拟器、审计库和基线。

```bash
"$py" -m unittest -v evidence.test_study
# 用旧的中位数实验重建开发期旁观轨迹
"$py" -m evidence.development > "$work/development.json"
cmp evidence/results/development.json "$work/development.json"
# 补充检查 256 个正常种子与十个开发案例
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m evidence.regression > "$work/regression.json"
cmp evidence/results/regression.json "$work/regression.json"
# 从已公开密钥重跑全部 480 个新条件，输出目录必须不存在
"$py" -m evidence.study evidence/results/seed.txt "$work/evidence-run"
cmp evidence/results/trials.jsonl "$work/evidence-run/trials.jsonl"
# 或者核验每个条件并直接重算统计
"$py" -m evidence.score --replay > "$work/replayed.json"
cmp evidence/results/summary.json "$work/replayed.json"
```

候选的参数来自上轮公开数据。从前一轮固定驾驶策略的同一条轨迹中，采集所有通过冲量下限检查的测量。每次测量包括步数、身体响应、两种时序对应的命令冲量和误差尺度。比较过改变全局切换概率、误差宽度、似然强度、测量时间间隔门槛、连续两次不一致后重置等做法。根据第 100 步误差及其在稳定条件上的退化情况，人工选择了当前规则。开发复现命令用最终程序逐局重建被选中的规则在上轮固定轨迹上的估计，核对原驾驶成绩和两个基准估计器。未保存所有淘汰方案的搜索过程。

[回归记录](results/regression.json)中，正常成绩按逐局回报、步数和结局核对。十个开发案例在单独进程中用默认数值选项重跑，同时核对 v0.5.0 的结果。复跑既有条件不会产生新的独立证据。

## 揭晓后的回归检查

下面的命令单独检查 Guarded。先重放旧六例和主盲测揭晓后的四例，再重放 Quick 的 480 个条件。first 是首次检测到允许加快的步数，null 表示从未允许。初始时刻已允许的回合与 Quick 对照，从未允许的回合与 v0.5.0 对照。最后单独检查正常环境。

```bash
"$py" -m evidence.guard_check > "$work/guarded.jsonl"
cmp evidence/results/guarded.jsonl "$work/guarded.jsonl"
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m evidence.nominal > "$work/nominal.csv"
cmp evidence/results/nominal.csv "$work/nominal.csv"
cmp inertia/results/nominal.csv "$work/nominal.csv"
"$py" -m unittest -v evidence.test_results
```
