# 复现审查

本次新实验使用项目根目录的 `adaptive.py`，对应本地提交 `5c980c4192628855d32175652434b4362ac15b0c`，SHA-256 为 `8cf70385d3fb161060612c75d03682817538a988bd04901f4ec035d094d047f9`。原缓存模型和原评测文件保持不变。以下命令从仓库根目录执行。输出重定向到新目录，保留已有文件。

## 已有结果的快速核查

Python 3.12、NumPy 2.3.5。单元测试和重算 Walker2d 统计量无需 MuJoCo。缓存的消融和压力测试依赖旧面板，首次运行前按[主文档](../README.md)准备。

```bash
export OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
python3 -B -m unittest -v
python3 -B review/score.py > "$work/scores.json"
diff -u review/scores.json "$work/scores.json"
python3 -B review/ablate.py > "$work/ablation.json"
python3 -B review/stress.py > "$work/stress.json"
diff -u review/ablation.json "$work/ablation.json"
diff -u review/stress.json "$work/stress.json"
```

`ablation.json` 和 `stress.json` 中的两元素场景数组依次为保持、改变。前者的 equal_world_delta_vs_mixture 按指标顺序表示等权平均未命中数和 Brier 的差值，负值表示该对照更好。后者 saved 为原版 revise 减去 Adaptive，正数表示 Adaptive 更好。压力测试按固定间隔交替，两条互补流独立复位。所有区间按整组重采样。它们是复用既有测试集的探索性诊断。

## 重跑独立的 Walker2d 测量

使用 Linux、Python 3.12、uv 和系统的 OpenGL/EGL 运行库。真实实验中的上游副本位于 `/workspace/scratch/review/hl-policy-audit`，解释器位于同级 `.venv/bin/python`。以下命令也可在新目录单独准备。会下载 EnvPool 的资产包。

```bash
work=$(mktemp -d)
rev=f01af16142d1988925ec2e78d6c61c03f7082082
git init -q "$work/audit"
git -C "$work/audit" fetch --depth=1 https://github.com/EZfan/hl-policy-audit.git "$rev"
git -C "$work/audit" checkout -q --detach FETCH_HEAD
test "$(git -C "$work/audit" rev-parse HEAD)" = "$rev"
uv venv --python 3.12 "$work/venv"
py="$work/venv/bin/python"
uv pip install --python "$py" 'gymnasium[mujoco]==1.2.3' mujoco==3.6.0 envpool==1.4.0 numpy==2.2.6
export PYTHONPATH="$work/audit/src"
export OPENBLAS_NUM_THREADS=1
"$py" -B review/sanity.py > "$work/sanity.csv"
"$py" -B review/walker.py > "$work/walker.csv"
"$py" -B review/torso.py > "$work/torso-dev.csv"
"$py" -B review/torso.py 1 > "$work/torso.csv"
cp review/score.py "$work/"
python3 -B "$work/score.py" > "$work/scores.json"
diff -u review/scores.json "$work/scores.json"
```

协议见 [transfer-plan.md](transfer-plan.md)。上游 [Exp 4A](https://github.com/EZfan/hl-policy-audit/blob/f01af16142d1988925ec2e78d6c61c03f7082082/src/hl_audit/ood_repair.py) 的原始条件、种子、1,000 步上限和均值回报定义均保留。直接调用其 `run_episode`、`make_env`、`stack_perturbations` 和 `CombinedOODWrapper`。本地薄封装逐步调用同一个 EnvPool 控制器并实现相同的 EMA 更新，避免加载无关的深度强化学习训练栈。仅重跑 Walker2d-v5，原脚本的神经网络、其余环境和完整 EMA 网格未重跑。

- `sanity.csv` 是 Exp 1 的 Walker2d 观测噪声分支，原始控制器、种子 0–9、标准差 0 和 0.05。两组平均回报之比为 38.976%。
- `walker.csv` 含 74 个种子 × 4 条件 × 7 个方法。100–109 是公开原始种子，51001–51064 是独立复核。原版 raw，固定指数平滑 ema70，始终用运动学预测 predict，单帧似然阈值 threshold，保留 3:1 偏好但不跨时刻更新 reset，单一 2% 切换率 single02，多速率 adaptive。
- `torso-dev.csv` 含 10 组通道与增益 × 3 个开发种子 × 4 条件。`torso.csv` 是选出的配置 1 在另 64 个种子 62001–62064 上的 5 方法 × 4 条件测试。两版的回报差异必须在各自相同的种子上计算。
- 所有控制器每个回合重置。第一帧直接使用原观测。后续仅使用相邻帧位置、速度和 Walker2d 的 0.008 秒时间间隔估计观测与运动学预测的偏差。干净和嘈杂状态采用近似似然，传入未修改的 Adaptive，后验低于 0.5 时才校正位置。CSV 中 gated 为校正步数。这个近似权重没有经过概率校准。
- `score.py` 检查每个种子、方法、条件恰好一次、回报有限、回合长度和触发次数。diff 为 Adaptive 减对照，回报越高越好。区间用 10,000 次按种子配对重采样；除事先指定的第一版 0.05 噪声对原控制器，其他结果均为描述性分析，未做多重比较校正。
