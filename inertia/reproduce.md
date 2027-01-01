# 复现与审计

在仓库根目录执行。盲测前推送的[冻结提交](https://github.com/chivee/ppl-heustic/commit/74dd99b516dc1cbbe134bd480b8494e970176bf6)包含控制器、环境、种子摘要、[协议](protocol.md)和开发回归。统计脚本于揭晓前本地提交在 `c786a28`，与结果一起推送。程序没有使用第三方保密服务。

## 只核对数据

仅需 Python 3.12 和 NumPy，建议使用 2.2.6。下面的命令不运行物理模拟。

```bash
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
sha256sum -c inertia/frozen.sha256
python3 -m inertia.development.export > "$work/settings.py"
cmp inertia/settings.py "$work/settings.py"
python3 -m inertia.score > "$work/scores.json"
python3 -m inertia.score --selections > "$work/selections.jsonl"
cmp inertia/results/scores.json "$work/scores.json"
cmp inertia/results/selections.jsonl "$work/selections.jsonl"
python3 -m unittest inertia.test_score inertia.test_contest
```

- [seed.txt](results/seed.txt) 是 128 位随机密钥的十六进制表示，按去掉行尾换行的文本核对 SHA-256。
- [search.jsonl](results/search.jsonl) 每行是一个实际评估过的条件。共享提案只存一次。以文件行号从 1 开始定位，单靠种子与试次无法区分不同分支。trial 0–3 是初始提案，4–5、6–7 分属两轮变异。记录中的 shared 只表示条件可复用。
- [selections.jsonl](results/selections.jsonl) 给出每个目标、每个种子的有序八个行号 search_lines，以及最终行号 chosen。行号指向 search.jsonl。broken 采用[协议定义](protocol.md)。同一条主成绩可能被多个目标选中。
- [reference.jsonl](results/reference.jsonl) 包含上轮策略在所有初始提案上的得分和步数。[changes.jsonl](results/changes.jsonl) 记录 96 次中途切换。estimates 按相对起始时刻的步数索引，依次是质量倍数的后验均值、后验标准差、累计有效测量次数。静态组以第 0 步为起点，中途切换组以施加变化的时刻为起点。last 代表最后一次做决策。
- [scores.json](results/scores.json) 中 paired 是十个预定主比较，targets 是同批入选记录中的分组表现。wins 和 losses 从本轮程序的角度计数，full 表示相应方法完成 1000 步的次数。distinct_breaks 按原记录去重，broken_seeds 按初态种子去重。static 和 changes 分别汇总静态和中途变化诊断，within_two_sd 为真实倍数在均值上下两个标准差内的样本比例。
- diagnostic 报告三个补充差值的描述性 95% 区间，均不计入主检验。用 default_rng(632017) 分层配对重采样 20,000 次，取 2.5% 和 97.5% 分位数。初始提案按同种子四点合并，按九个族分层。静态物理组只含一个族。中途切换按轻重和噪声四种组合分层。补充区间没有做多重比较校正。

[核验程序](score.py)从密钥重建两个变异阶段，逐行比对种子、参数、试次和策略，另用独立的排名函数检查每组最高分。主检验只读取搜索当时的成绩。重放命令不会回填或更新任何分数。

## 物理模拟与单局重放

Linux x86-64、Python 3.12、NumPy 2.2.6、EnvPool 1.4.0、Gymnasium 1.2.3、MuJoCo 3.6.0。带扰动的模拟使用 Gymnasium，正常验收使用 EnvPool。按[环境安装说明](../robust/reproduce.md#运行环境)设置 py、work、PYTHONPATH 和 OPENBLAS_NUM_THREADS。外部审计工具固定在 EZfan/hl-policy-audit 的 `f01af16142d1988925ec2e78d6c61c03f7082082`。云端现有环境可直接设置这些变量。

```bash
work=$(mktemp -d)
py=/workspace/scratch/review/.venv/bin/python
audit=/workspace/scratch/review/hl-policy-audit
export PYTHONPATH="$PWD:$PWD/review:$audit/src"
export OPENBLAS_NUM_THREADS=1
"$py" -m unittest -v inertia.test_policy inertia.test_contest inertia.test_score inertia.test_results

# 旧六例，包含两种对照、上轮程序和固定质量消融
"$py" -m inertia.six > "$work/six.jsonl"
cmp inertia/results/six.jsonl "$work/six.jsonl"

# 256 局正常成绩
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m inertia.nominal > "$work/nominal.csv"
cmp inertia/results/nominal.csv "$work/nominal.csv"

# 重放专攻阈值时本轮回报最低的入选点。也可用任意 chosen 行号
line=$("$py" -c 'import json;print(json.load(open("inertia/results/scores.json"))["targets"]["threshold"]["lowest_line"])')
"$py" -m inertia.replay --line "$line"

# 首次揭晓后对四个反例做的同种子诊断
"$py" -m inertia.diagnose > "$work/failures.jsonl"
cmp inertia/results/failures.jsonl "$work/failures.jsonl"

# 全部入选点去重后重放，并核对中途切换
"$py" -m inertia.replay --changes
```

## 从头复跑搜索

以下输出目录必须不存在。使用已公开密钥重建相同实验不产生独立新证据。更换处理器或数值库可能改变浮点结果，继而改变搜索路径。

```bash
"$py" -m inertia.run inertia/results/seed.txt "$work/run"
for file in search.jsonl reference.jsonl changes.jsonl seed.txt; do
    cmp "inertia/results/$file" "$work/run/$file"
done
"$py" -m inertia.score --folder "$work/run" > "$work/rerun.json"
cmp inertia/results/scores.json "$work/rerun.json"

# 可选，另需 Matplotlib 与 Noto Sans CJK 字体
python3 -m inertia.plot
```

[开发说明](development/README.md)记录了三条参数搜索路径、候选选择、物理推导与复现方法。正式运行不需要 C++ 编译器。
