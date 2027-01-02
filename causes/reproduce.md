# 重建与复现

在仓库根目录运行命令。控制器、评测程序、协议、开发回归及随机密钥承诺先在 [2300e65](https://github.com/chivee/ppl-heustic/commit/2300e65) 公开。得分核验、区间算法和诊断程序在揭晓前的 [80ef7b6](https://github.com/chivee/ppl-heustic/commit/80ef7b6) 公开。盲测由同一团队编写，没有使用第三方保管密钥。密钥摘要验证抽样的一致性，无法独立证明执行期间无人查看密钥。

## 只核验原始记录

需要 Python 3.12 和 NumPy 2.2.6。无需模拟器。保留搜索发生时的成绩，不使用重放输出替换。

```bash
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
python3 -m causes.score > "$work/summary.json"
cmp causes/results/summary.json "$work/summary.json"
python3 -m causes.score --selections > "$work/selections.jsonl"
cmp causes/results/selections.jsonl "$work/selections.jsonl"
python3 -m causes.diagnostic > "$work/diagnostic.json"
cmp causes/results/diagnostic.json "$work/diagnostic.json"
python3 -m causes.replay --failures > "$work/failures.jsonl"
cmp causes/results/failures.jsonl "$work/failures.jsonl"
python3 -m unittest causes.test_contest causes.test_score
```

[程序](score.py)依次检查前几轮依赖、本次代码、协议和开发回归的文件摘要。以密钥再生每个初态以及逐轮变异，核对原始数据中的种子、参数、试次、分组、回报、步数、跟踪时间点和搜索预算。独立重写攻击排名，重新比对获选点。18 个对比共同按种子重采样。详见[协议](protocol.md)。

| 记录 | 含义 |
|---|---|
| [seed.txt](results/seed.txt) | 32 位小写十六进制密钥，对不含换行的文本求 SHA-256 |
| [search.jsonl](results/search.jsonl) | 每行一次实际评测，四个主策略共用外部条件。多条路径完全相同的评测只保存一次 |
| [selections.jsonl](results/selections.jsonl) | 每条路径的八个行号和获选行号，均从 1 开始，对应 search.jsonl |
| [controls.jsonl](results/controls.jsonl) | 每个种子第一条提案额外评测的五个控制器。未参与搜索 |
| [known.jsonl](results/known.jsonl) | 先前六例和四例的开发回归 |
| [nominal.csv](results/nominal.csv) | 同种子的原版正常环境验收 |
| [summary.json](results/summary.json) | 预设的主检验、分组统计、最差回报和反例行号 |
| [diagnostic.json](results/diagnostic.json) | 质量、抓地力、俯仰偏差诊断和单组件消融 |
| [failures.jsonl](results/failures.jsonl) | 所有入选且满足可解定义的不同搜索点及其攻击目标 |

前四个提案里，walker 的 measurements 按绝对步数保存质量后验均值、质量后验标准差、起步抓地力估计、跑动时抓地力指标、用于补偿的俯仰偏差。relaxed 是实际进入恢复原步态分支的步数。诊断表用相对变化时间标记，固定扰动从零开始。只统计该时刻仍有读数的局，提前跌倒会影响后期样本构成。pitch_mae 的参照是叠加到该帧的实际误差，包含随机噪声。它并非无噪声的系统性偏差。

[消融统计](diagnostic.py)用第一条提案，比较完整控制器减单个变体。给出附加的描述性 95% 配对区间，按扰动族分层，default_rng(4301) 依次抽样 20000 次。changed 为回报不完全相同的局数。单组诊断和这些区间不纳入 18 项联合成功判据。

## 在模拟器中重放

按[环境说明](../inertia/reproduce.md#物理模拟与单局重放)安装依赖，设置 py、work、PYTHONPATH 和 OPENBLAS_NUM_THREADS。云端现有环境可用以下设置。正式成绩由 Gymnasium 1.2.3、MuJoCo 3.6.0 和 EnvPool 1.4.0 生成。不同处理器的浮点运算顺序可能改变较长的轨迹。

```bash
py=/workspace/scratch/review/.venv/bin/python
audit=/workspace/scratch/review/hl-policy-audit
export PYTHONPATH="$PWD:$PWD/review:$audit/src"
export OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
"$py" -m unittest causes.test_policy causes.test_contest causes.test_score
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m causes.nominal > "$work/nominal.csv"
cmp causes/results/nominal.csv "$work/nominal.csv"
"$py" -m causes.known > "$work/known.jsonl"
cmp causes/results/known.jsonl "$work/known.jsonl"
# 单个原日志行、全部可解反例、全部去重后的入选点
"$py" -m causes.replay --line 1
"$py" -m causes.replay
"$py" -m causes.replay --all-selected
# 用公开密钥从零运行原搜索与消融。指定的输出目录必须尚未创建。
"$py" -m causes.run causes/results/seed.txt "$work/rebuild"
cmp causes/results/search.jsonl "$work/rebuild/search.jsonl"
cmp causes/results/controls.jsonl "$work/rebuild/controls.jsonl"
```

## 重建开发增益

[开发说明](development/README.md)给出参数选择和近似模型。导出使用已经存档的搜索中心，只需要 NumPy。重新执行无梯度搜索另需物理环境、g++ 和 OpenMP。各行中心是更新之前的值。

```bash
"$py" -m causes.development.export > "$work/settings.py"
cmp causes/settings.py "$work/settings.py"
for name in delay mixed; do
  file="causes/development/$name.jsonl"
  "$py" -m causes.development.search "$name" "$(wc -l < "$file")" > "$work/$name.jsonl"
  cmp "$file" "$work/$name.jsonl"
done
```

## 补充诊断

```bash
python3 -m causes.explain > "$work/decomposition.json"
cmp causes/results/decomposition.json "$work/decomposition.json"
"$py" -m causes.explain --witnesses > "$work/diagnoses.jsonl"
cmp causes/results/diagnoses.jsonl "$work/diagnoses.jsonl"
# 重画图表还需要 Matplotlib 和 Noto Sans CJK JP
python3 -m causes.plot
```

[回报分解](results/decomposition.json)把回报写成步数乘以实际每步平均回报。两者的回报差精确等于步数差乘两者平均的每步回报，加上每步回报差乘两者的平均步数。另按双方是否走满列出四类贡献，每项贡献除以全部入选数。这是描述性恒等式，不能直接解释因果效应。

[反例诊断](results/diagnoses.jsonl)先核对四个主控制器的重放成绩与原始搜索记录逐项一致，再用相同初态和外部随机序列，逐项去掉全部观测误差、去掉延迟、恢复单位质量或单位摩擦，另测四种消融及上一版。只在存在相应扰动时重跑该项。各项都会改变之后的身体轨迹。它们不参与主检验。
