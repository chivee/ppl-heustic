# 复现单目标盲测

从仓库根目录运行。实际平台为 Linux x86-64、Python 3.12、NumPy 2.2.6、EnvPool 1.4.0、Gymnasium 1.2.3 与 MuJoCo 3.6.0。EnvPool 原生环境用于官方正常检查，Gymnasium 后端用于带扰动的实验。不会跨后端直接计算配对差值。

## 仅核对数据

只需要 Python 及 NumPy。检查文件摘要、随机种子承诺、逐轮生成与选择、全部复测参数、程序配对、记录完整性及正常成绩，再计算统计量。这里不重跑物理模拟。

```bash
work=$(mktemp -d)
sha256sum -c robust/frozen.sha256
python3 -m robust.score > "$work/verified.json"
diff -u robust/results/scores.json "$work/verified.json"
```

[策略](policy.py)提交于 `0c5121a`，[评测协议](protocol.md)及生成器提交于 `0d574a0`，随机数摘要提交于 `610b1e7`。统计脚本在运行中、成绩写出前提交于 `652dfcc`。每行 JSON 记录一个参数点、种子和对应所有程序的成绩。搜索时同一族同一 lane 的八个点共享种子，各自的 trial 为 0–7。复测时 trial 为 0–2。所有公开记录可以重放，再次运行同一批数据不构成新的盲测。

## 运行环境

本机可直接使用已有目录。

```bash
work=$(mktemp -d)
py=/workspace/scratch/review/.venv/bin/python
audit=/workspace/scratch/review/hl-policy-audit
export PYTHONPATH="$PWD:$PWD/review:$audit/src"
export OPENBLAS_NUM_THREADS=1
```

其他 Linux 机器可安装 uv 并用下列命令准备干净环境。仅运行策略和正常检查无需安装外部审计工具。策略文件依赖仓库中的 `blind/observer.py`。

```bash
work=$(mktemp -d)
uv venv --python 3.12 "$work/venv"
py="$work/venv/bin/python"
uv pip install --python "$py" 'gymnasium[mujoco]==1.2.3' mujoco==3.6.0 envpool==1.4.0 numpy==2.2.6
audit="$work/audit"
rev=f01af16142d1988925ec2e78d6c61c03f7082082
git init -q "$audit"
git -C "$audit" fetch --depth=1 https://github.com/EZfan/hl-policy-audit.git "$rev"
git -C "$audit" checkout -q --detach FETCH_HEAD
test "$(git -C "$audit" rev-parse HEAD)" = "$rev"
export PYTHONPATH="$PWD:$PWD/review:$audit/src"
export OPENBLAS_NUM_THREADS=1
```

## 逐局或全部复跑

```bash
"$py" -m unittest -v test_policy blind.test_observer blind.test_challenge blind.test_score \
    robust.test_policy robust.test_challenge robust.test_score
# 上轮九个反例、新版在旧 90 个实例上的表现和旧例消融
"$py" -m blind.targeted --replay > "$work/previous.json"
diff -u blind/results/targeted.json "$work/previous.json"
"$py" -m robust.development > "$work/development.csv"
diff -u robust/results/development.csv "$work/development.csv"

# 正常检查，按 HL 原版复现设置禁用 AVX512F
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m robust.nominal > "$work/nominal.csv"
diff -u robust/results/nominal.csv "$work/nominal.csv"

# 复测的新反例，或指定任意一局
"$py" -m robust.replay
"$py" -m robust.replay --family drift_lag --lane 0 --trial 1
"$py" -m robust.replay --panel search --family offset --lane 1 --trial 5

# 完整重放。输出目录必须是新目录
"$py" -m robust.run robust/results/key.txt "$work/replay" --workers 4
cmp robust/results/episodes.jsonl "$work/replay/episodes.jsonl"
"$py" -m robust.score "$work/replay" > "$work/replay/scores.json"
diff -u robust/results/scores.json "$work/replay/scores.json"

# 可选，另需 matplotlib 和 Noto Sans CJK 字体
python3 -m robust.plot
```

平台或数值库差异可能使轨迹和后续变异选择发生变化。生成新挑战时应在新版本固定策略、挑战族和判据，再运行 `python -m robust.run 私有文件路径`，把标准输出的摘要提交为新版本 `robust/key.sha256`，密钥在整轮结束前保密。这个机制只能核对文件与随机数，不能证明第三方隔离。

## 纯延迟诊断

```bash
"$py" -m robust.latency > "$work/latency.csv"
diff -u robust/results/latency.csv "$work/latency.csv"
```

该脚本在结果揭晓后重跑全部 48 局纯延迟复测，读出控制器首次进入校正状态及首次提前预测的步数。它会逐局验证成绩与原记录完全一致。空值表示该局从未触发。延迟次数和真实开始步数只用于诊断，控制器不可见。
