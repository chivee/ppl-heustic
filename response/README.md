# v0.4.1 · 行走中突然出现动作延迟

[代码](policy.py) · [冻结说明](freeze.md) · [补充盲测协议](protocol.md) · [逐局数据](results/episodes.jsonl) · [统计与失败](results/scores.json)

[上一轮的纯延迟诊断](../robust/results/latency.csv)发现，42/48 局没有启动补偿。最常见的原因是第一步正常、测量也正常，之后才突然发生延迟。控制器内部已经观察到关节响应变慢，但保护正常步态的门槛过高。

**只改了一处常数。** 将滞后指标触发校正的门槛从 0.70 降到 0.50。该指标根据最近的命令变化与关节加速度是否同向计算。它不是概率。其余代码与 v0.4.0 一致。官方 256 局的逐局回报、步数和结局仍与 HL 原版相同，均分 **7406.50**。

```python
from response.policy import CompensatedWalker

agent = CompensatedWalker()
act = agent.start()  # 每次环境重置都重新创建
# command = act(observation, step)
```

运行时只接收公开的 17 维观测与从零起算的步数，只保存本局观测和自己计算的控制信息。没有实际执行动作、延迟标签、模拟器内部状态或未来信息。安装 NumPy 2.2.6、Gymnasium 1.2.3 和 EnvPool 1.4.0。保留仓库中的 `blind/observer.py`，无需额外概率编程语言。

## 全新纯延迟攻击

在时刻 15–199 之间启动延迟。传感器无噪声。针对新策略独立搜索 48 组，每组评估八个候选，留下一个最强攻击参数。四个全新种子复测每一组，共运行 1920 局。发现阶段用来找失败，复测阶段衡量改变初态和随机性后的回报。结果分别列出。

| 平均回报 | HL 原版 | 旧阈值 | v0.4.0 | v0.4.1 |
|---|---:|---:|---:|---:|
| 直接选中的 48 局 | 2651 | **3368** | 未参评 | 2537 |
| 全新种子复测 192 局 | 2482 | 2485 | 2542 | **4100** |
| 其中持续延迟 64 局 | 1487 | 1543 | 1660 | **2981** |
| 其中随机延迟 64 局 | 2795 | 2863 | 2805 | **4504** |
| 其中分段延迟 64 局 | 3162 | 3047 | 3163 | **4816** |

预先约定的三项复测比较均通过。按族分层，以整组四个种子为单位重采样 40,000 次，单项双侧区间经 Bonferroni 校正后覆盖率为 98.3333%。

| 新版减对照 | 平均回报差 | 区间 | 参数组胜数 |
|---|---:|---:|---:|
| HL 原版 | +1619 | [1247, 1984] | 46 / 48 |
| 旧阈值 | +1616 | [1236, 1986] | 45 / 48 |
| v0.4.0 | +1558 | [1189, 1924] | 45 / 48 |

补充版在 192 局复测中跑满 1000 步 43 次，原版 11 次，旧阈值 13 次。仍有 36 局回报低于旧阈值。在直接选中的 48 局上，没有一局跑满。发现阶段有 4 个可解反例，复测发现 1 个。该复测种子 3798389881 的四种方法均已精确重放，补充版在第 455 步结束，得分 2755，旧阈值走满 1000 步，得分 7112。可解反例采用[上一轮的严格定义](../robust/protocol.md)，短局不一定满足该定义。

这是一次新的纯延迟测试。[六族主实验](../robust/README.md)的预定结果对应 v0.4.0，两个版本及两个面板不可混为同一次盲测。挑战由同一团队设计，独立进程一次跑完才公开分数。没有第三方保密评测，也没有运行 RoboNemesis 官方任务。

## 旧面板的回归检查

[回归记录](results/regression.csv)显示，旧九例的分数与 v0.4.0 逐局相同，均分 6914，八局走满。在六族旧面板上，五个非纯延迟族的 240 局逐局分数均未改变。纯延迟的 48 局均分从 3686 提至 4893，六族总均分从 4581 提至 4782。这些数据已用于定位问题，仅作回归检查。

## 复现

策略冻结于 `c21a4d7`，补充协议与生成器 `6a79469`，密钥摘要 `da113ac`，揭晓前统计脚本 `da6a903`。准备环境请沿用[上一轮的安装说明](../robust/reproduce.md)，在仓库根目录运行。重算统计量只需 NumPy。重放模拟器需设置文档中的 PYTHONPATH。

```bash
sha256sum -c response/frozen.sha256
"$py" -m unittest -v response.test_study
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m response.nominal
"$py" -m response.score --replay > "$work/lag-scores.json"
diff -u response/results/scores.json "$work/lag-scores.json"
"$py" -m response.study response/results/key.txt "$work/lag-replay"
cmp response/results/episodes.jsonl "$work/lag-replay/episodes.jsonl"
"$py" -m response.regression > "$work/lag-regression.csv"
diff -u response/results/regression.csv "$work/lag-regression.csv"
```
