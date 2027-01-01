# 复现直接攻击测试

以下命令从仓库根目录执行。候选策略、对照、生成器、判据与随机数摘要随 `0d751e1` 一同提交并推送后才运行盲测。分析脚本在揭晓前本地提交于 `e51ce0c`，随结果一起推送。没有沿用上一轮种子。测试使用 Linux x86-64、Python 3.12、NumPy 2.2.6、EnvPool 1.4.0、Gymnasium 1.2.3、MuJoCo 3.6.0。

## 只核对数据

只需 Python 和 NumPy。脚本首先验证文件摘要和种子承诺，复原每轮变异与选择。随后独立遍历每组八条记录确认最高排序键，检查入选记录的种子、参数、补充参考策略和对照配对，再计算主统计量。主指标完全由原始 search.jsonl 得出。

```bash
work=$(mktemp -d)
sha256sum -c direct/frozen.sha256
python3 -m direct.score > "$work/scores.json"
python3 -m direct.score --selected > "$work/selected.jsonl"
cmp direct/results/scores.json "$work/scores.json"
cmp direct/results/selected.jsonl "$work/selected.jsonl"
python3 -m direct.development.tune

# 揭晓后追加的对称攻击诊断
python3 -m direct.symmetric > "$work/symmetric.json"
cmp direct/results/symmetric.json "$work/symmetric.json"
```

- [search.jsonl](results/search.jsonl) 是搜索当时的 1728 个配对点，按轮次、族、组和 trial 排列。每行含同一 seed 的三种策略原始成绩。trial 0–3 由独立参数抽样产生，4–5 和 6–7 分别是两轮变异。
- [previous.jsonl](results/previous.jsonl) 仅含选完后在同种子、同参数上跑的 v0.4.1。它从未参与选择。
- [selected.jsonl](results/selected.jsonl) 是上述两份记录的核对视图。每行含一个入选实例。用 family、lane、trial、seed 可在搜索原始记录定位。broken 标志按[协议](protocol.md)定义。绑定密钥的摘要对 seed.txt 去掉末尾换行后的文本计算。
- [scores.json](results/scores.json) 含完整均值、逐局胜负、分族指标、配对区间、反例种子列表、不同挑选规则下的结果。所有收益均为正向指标。wins_for_direct、ties、losses_for_direct 分别从本轮新策略的视角统计。

## 揭晓后的检查

[symmetric.jsonl](results/symmetric.jsonl) 的前 1728 行是以 v0.4.1 为目标的另一轮搜索。最后 216 行是在那些入选条件上运行本轮策略的结果。与主记录完全相同的策略、种子与扰动组合直接复用原成绩。校验程序按旧版自己的得分逐轮重建变异，核对共享数据，输出[对称攻击诊断](results/symmetric.json)。每个版本都受专门攻击时的均分之差按同族同种子配对，各族独立按组有放回重采样 20,000 次，取 2.5% 和 97.5% 分位点。该比较未预注册。

[traction.csv](results/traction.csv) 针对物理参数变化族的 24 个入选条件，用冻结的本轮策略交叉开关质量与惯量缩放、摩擦缩放、观测误差，共 192 局。缩放为 1 表示恢复默认，观测误差包含偏差和噪声。original_break 始终指向未经改动的原攻击结局。三种扰动均保留时先验证原分数与步数完全一致。改变扰动后的分数只用于诊断。

## 运行物理模拟

先按[以前的安装说明](../robust/reproduce.md)在当前 shell 设置 `py`、`work`、`PYTHONPATH` 和 `OPENBLAS_NUM_THREADS=1`，上游审计仓库固定为 `f01af16142d1988925ec2e78d6c61c03f7082082`。控制器本身不依赖该审计仓库。

快速检查最大失分实例。下方种子可以换成入选表中的任意一个。程序先从完整日志恢复获选点，再模拟三项主成绩和旧版参考。

```bash
"$py" - <<'PY'
from direct.run import trial, reference
from direct.score import verify
log, picks, old, _ = verify()
case = next(c for c in picks if c.seed == 5167414452)
print(case)
scores = trial(case)
previous = reference(case)
if scores != log[case] or previous != old[case]:
    raise ValueError("replay mismatch")
print(scores, previous)
PY
```

以下命令分别核对主实验与追加检查。

```bash
"$py" -m unittest -v direct.test_policy direct.test_score direct.test_results
# 旧八例和公开正常成绩
"$py" -m direct.previous > "$work/eight.csv"
cmp direct/results/eight.csv "$work/eight.csv"
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m direct.nominal > "$work/nominal.csv"
cmp direct/results/nominal.csv "$work/nominal.csv"

# 逐局重跑所有入选轨迹，出现任何差异就失败，原始分数不会被修改
"$py" -m direct.score --replay > "$work/replayed.json"
cmp direct/results/scores.json "$work/replayed.json"

# 完整重跑，输出目录必须不存在
"$py" -m direct.run direct/results/seed.txt "$work/rerun"
cmp direct/results/search.jsonl "$work/rerun/search.jsonl"
cmp direct/results/previous.jsonl "$work/rerun/previous.jsonl"
"$py" -m direct.score --folder "$work/rerun" > "$work/rerun/scores.json"
cmp direct/results/scores.json "$work/rerun/scores.json"

# 在旧的 240 局纯延迟样本上关闭踝部检验，其他设置不变
"$py" -m direct.diagnose > "$work/ankle.csv"
cmp direct/results/ankle.csv "$work/ankle.csv"

# 揭晓后追加的两个诊断
"$py" -m direct.symmetric --generate "$work/symmetric.jsonl" > "$work/symmetric.log"
cmp direct/results/symmetric.jsonl "$work/symmetric.jsonl"
"$py" -m direct.traction > "$work/traction.csv"
cmp direct/results/traction.csv "$work/traction.csv"

# 可选，另需 matplotlib 与 Noto Sans CJK 字体
python3 -m direct.plot
```

本机还按[开发记录](development/README.md)运行了 `"$py" -m direct.development.tune --rounds 60`，两条搜索路径的 60 个和 55 个中心都与存档吻合。控制参数和主实验日志可分别核对。

重放不会形成独立新证据。若换用不同 CPU 或数值库，浮点差异可能改变轨迹，也会改变后续变异。离线 C++ 搜索器不参与正式盲测，重放正式结果无需编译。
