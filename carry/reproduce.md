# 专攻中位数盲测的复现

在仓库根目录执行。[2038ffe](https://github.com/chivee/ppl-heustic/commit/2038ffe) 同时冻结策略、攻击、评分、协议、回归和密钥承诺。旧的 [288 个随机条件](../pressure/results/trials.jsonl) 用于本轮开发。新攻击使用独立的种子范围。保管密钥、运行攻击和分析结果由同一方完成。

## 只验证搜索

只需 Python 3.12 与 NumPy 2.2.6。评分从公开的密钥重建三组 72 个初态、所有变异和八选一排名，使用获选的原始行号。主实验与本补充实验分别有独立的协议和结果。

```bash
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
python3 -m carry.score > "$work/summary.json"
cmp carry/results/summary.json "$work/summary.json"
python3 -m unittest carry.test_results
```

[搜索日志](results/search.jsonl)逐行保留五种方法，score 为累计回报，steps 为实际步数。light 统计保持轻载步态的帧数，free 统计放宽常载检查的帧数。[汇总文件](results/summary.json)的 selected 存原始记录行号，从 1 起。wins_all 只比较用户要求的三个基线。在攻击者用差值挑选后，Walker 与 Smooth 的比较描述前者在后者遭受定向攻击时的表现。它不能替代以 Walker 为被攻击者时的比较。

## 重放

按[主实验说明](../causes/reproduce.md#在模拟器中重放)设置 py、work、PYTHONPATH 和 OPENBLAS_NUM_THREADS。以下依次核对开发记录、十例、官方回归，重放 72 个获选点的五种方法，最后可完整重跑 576 个点。只在正常回归时禁用 AVX512F。

```bash
"$py" -m unittest carry.test_study carry.test_results
"$py" -m carry.development > "$work/development.jsonl"
cmp carry/results/development.jsonl "$work/development.jsonl"
"$py" -m carry.known --known > "$work/known.jsonl"
cmp carry/results/known.jsonl "$work/known.jsonl"
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m carry.known > "$work/nominal.csv"
cmp causes/results/nominal.csv "$work/nominal.csv"
"$py" -m carry.score --replay > "$work/replay.json"
cmp carry/results/summary.json "$work/replay.json"
"$py" -m carry.study carry/results/seed.txt "$work/rebuild"
cmp carry/results/search.jsonl "$work/rebuild/search.jsonl"
```

## 参数选择

[开发重放](development.py)在冻结后整理了用过的分支，并重放了最终策略，使用的条件全部来自上一次实验。每个回合计数 relax 标志在相邻决策间的变化次数，初始为关。计数包含进入、退出两个方向。没有跨回合记忆。

| 突然变轻，48 局 | 平均回报 | 走满 | 平均切换次数 |
|---|---:|---:|---:|
| 省去摩擦门槛 Always | 6804 | 34 | 2.71 |
| 加上 0.40 次方的轻载动作缩放 | 7016 | 44 | 3.52 |
| 保持轻载步态，缩放 0.22 次方 | 7154 | 45 | 1.00 |
| 保持轻载步态，缩放 0.47 次方 | 7142 | 46 | 1.02 |
| 加入变重证据检查的完整 Smooth | 7154 | 45 | 1.00 |

0.22 在这里均分最高，0.47 多走满一局。两者的差距很小。姿态变化、缩放和后续观测相互影响，这几行无法单独确定各项贡献。

在种子 8332668471，载荷增加约 8.2%，Always 在第 445 步恢复原步态，之后长期缺少有效冲量测量。用距离上次测量 80 步的硬超时可以救回这一局，回报 6599。按后验判断是否出现变重信号，并要求随后再获得八条有效读数，同样救回了这一局，回报 6558。还在只改摩擦、轻微噪声和变重三组中，按原记录顺序各取最多 14 局 Always 实际触发过额外接管的条件，检查两种选择的代价。详见[开发数据](results/development.jsonl)。这些条件经过挑选，不能用来估计盲测胜率。

| 开发筛选子集 | Always 均分 / 走满 | 硬超时 | Smooth |
|---|---:|---:|---:|
| 只改摩擦，14 局 | 7047 / 14 | 6628 / 11 | 6951 / 13 |
| 轻微噪声，14 局 | 6978 / 14 | 6732 / 12 | 6972 / 14 |
| 变重，2 局 | 5312 / 1 | 6539 / 2 | 6518 / 2 |

只改摩擦的子集里，新规则仍引入一次早停。轻微噪声组和此处的变重子集不在本次三类攻击中，不能从补充盲测推断它们的表现。
