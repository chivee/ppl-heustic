# 从旧闭环轨迹开发 Drive

这些记录均早于新种子。已公开的 Cadence 两组各取三类新扰动的首四个共同随机提案，限到达第 405 步且进入相位反馈的 558 条。第一组 280 条拟合测量函数，第二组 278 条标定误差、筛选控制候选。两组均属开发数据，同一初态的不同提案可能相关。

## 测量和后验

[拟合](fit.py)在第一组的 78 项统计量上做标准化岭回归，用正规方程求解，惩罚系数为 4。第二组原始质量读数的均方根误差为 0.01091，五次冲量中位数为 0.02698，按不确定性切换的旧读数为 0.02492。三个数字分别用于高斯似然。在第二组用 0.75 后验阈值时，新观测模型能分开两种质量。这些残差只用于设定参数。其在新初态上的泛化须另测。

## 动作选择过程

[初筛](search.py)从第一组保存的状态起步。复用 Stride 的 C++ 近似仿真器，投影 310 步，近似高度和相位、固定俯仰修正。先比较速度和力矩增益，再分别在轻载、常规、混合、高摩擦和低摩擦上做 44 轮搜索，每轮 12 个向量、8 个旧状态。按均值和最差两局选出四个候选更新搜索分布，提前终止另扣分。未使用神经网络或梯度。各参数组依次是速度目标、投影时间调整、五个位置偏差、四个速度增益调整和一个固定的力矩系数输入。最后一项是控制参数，并非对物理质量的估计。

完整 Python 闭环另做三次筛选，每次都将每个候选跑到终止或第 1000 步。每个分叉都验证 Cadence 的原分数和步数。三个样本集合存在重叠。

- [首轮 64 局](pilot.jsonl)检查三次搜索的末轮中心。轻载专用设置在 32 条轻载轨迹上两次未走满，均分只比 Cadence 多 93 分，常规质量专用设置在相同轨迹上反而多 165 分。说明短预测窗口会误导选择。
- [第二次 80 局](alt.jsonl)中，back 是轻载中心速度目标下调 0.25，norm 为常规第 33 轮速度目标下调 0.22。前者在轻载上平均比后者约高 90 分，在常规质量上低约 327 分。由此取 100 和 300 作为两类选档代价的近似量级。back 在[历史第 19 条](rejected.jsonl)只走了 895 步，因此放弃。该历史轨迹另作速度和增益试探，作为开发样本。
- [第三次 126 局](second.jsonl)增加旧后验均值高于 0.92 的减重情况。比较常规档和四个降低速度目标与力矩系数的轻载候选。选用编号 3，速度目标下调 0.22，力矩系数下调 0.10。它在 90 条轻载上平均比常规档高约 124 分，在 36 条常规质量上低约 207 分。其轻载最差相对 Cadence 损失约 901 分，其他三个均超过 1100 分。最终[参数](settings.py)同时保留混合环境的末轮中心作固定对照。动作取舍是人工开发判断，未声称全局最优。

## 从旧轨迹重建

采用上级文档的完整仿真环境，另需 g++ 和 OpenMP。从仓库根目录运行。不同浮点平台可能影响搜索轨迹，正式复现应直接用已冻结的两个 JSON 文件。

```bash
set -eu
d=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
python -m drive.development.snapshots "$d/data"
python -m drive.development.fit "$d" "$d/sensor.json"
python -m drive.development.search "$d"
python -m drive.development.settings "$d" > "$d/settings.json"
cmp "$d/sensor.json" drive/sensor.json
cmp "$d/settings.json" drive/settings.json
python -m drive.development.pilot "$d" > "$d/pilot.jsonl"
python -m drive.development.pilot "$d" --alt > "$d/alt.jsonl"
python -m drive.development.check "$d" > "$d/second.jsonl"
for n in pilot alt second; do cmp "$d/$n.jsonl" "drive/development/$n.jsonl"; done
```
