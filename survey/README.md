# 有没有在大型基准上全面超过 HL Code 的程序？

**截至 2027 年 1 月 2 日，还没有这个证据。** 仓库已有的 Drive 是 Walker2d 控制器。本轮新增了跨领域实验。证据最强的是一组非平稳决策问题，最接近完整套件的是 HeurBench 的最终代码测试。两项使用不同程序，没有把不同任务的分数合并成一个胜率。

| 检验范围 | 与谁比 | 能支持的结论 |
|---|---|---|
| 翁家翌的 MuJoCo 11 项 | 原始 HL Code 逐局记录 | 只覆盖 Walker2d，正常 256 局全平，另十项未实现 |
| 外部审计中 Walker2d 的 24 行 | 原版 EnvPool Walker2d | Drive 按行均分 15 胜 7 平 2 负 |
| HeurBench 的 3 项 × 3 阶段 | 每项 15 个公开最终程序 | 按单个程序跨阶段均分，调度略高，其余两项靠上游参考代码满分持平。对逐阶段最高分则 7 平 2 负 |
| 非平稳老虎机 P0–P5 重建 | 四个公开 C++ 策略，含概率方法 | 同一程序在新种子上 24 项均分全部胜出，24 项校正区间下界均为正 |
| HLBench 42 题、HeurTS、AIOGym Bench v2 | 各自的官方程序和协议 | 尚无整套同条件结果，不能用相似任务替代 |

这里的“全面领先”要求在全套任务、相同信息及预算、同一评价器上逐项有优势。满分项最多只能持平。因此另报“各项不退步且有提升”的结果。样本均值接近或未检出差异，不能证明不退步。HL 允许写出概率程序，下面的对手本身也有统计推断。能检验的是具体程序的差距。

## 近期可用的基准

按 UTC 查询 1 月 1–2 日创建或更新的 GitHub 仓库，补查 12 月下旬相关工作。检索词包括 Heuristic Learning、beating-neural-nets、HLBench、Walker2d、启发式学习、benchmark。核对 README、评价器、成绩文件与上游引用。[20 个仓库与时间戳](sources.csv)记录检索时的默认分支提交，建库时间与论文发表日分别看待。arXiv 直连受限，[1 月 1 日公开日索引](https://github.com/xmkxabc/InsightArxiv/blob/9271cd927c0f3e3a334846548f8d8b7ccdb72eb1/data/2027-01-01.jsonl#L410)能核实 HeurTS，未覆盖 1 月 2 日所有预印本。

| 项目 | 实际规模与可用材料 | 对本项目的价值和门槛 |
|---|---|---|
| [HLBench](https://hlbench.github.io/) · 1 月 2 日创建 | [42 题、8 个领域](https://github.com/hlbench/hlbench.github.io/blob/24495dc5c9d42c4bb9b4fa674492ec1d8fdfeb52/hlbench-v1.json)，20 主线、10 专项、12 扩展，公开 Astra、Neon、DeepSeek 结果 | 最适合跨领域比较。此快照可读指标和相关来源，未找到配套的完整可执行评价器及其引用的 specs/28.md。第 21 题为容量 4897 的在线缓存，第 28 题为 768 条非平稳流，第 32 题 Walker Run 不能直接代入 Walker2d 分数，第 39 题双源定位有 30 次自适应测量 |
| [HeurBench v0.1](https://github.com/Tastick0829/heurbench/tree/0fb481b1c6e05728a99d26fb6d9ce63e6468ac48) · 1 月 2 日创建 | 三任务各三阶段，三种反馈 × 五次重复。标准库评价器和 45 个最终程序齐全 | 最快能复核整个任务集。原研究考察三轮修改与遗忘。本轮只检验最终程序 |
| [HeurTS](https://github.com/lixus7/HeurTS/tree/fc4ff10c41fcc76a75b2d58cd6258391ff99296a) · 12 月 31 日创建，1 月 2 日更新 | [论文](https://arxiv.org/abs/2612.50186)，11 组标准长预测、7 组其他长预测、GIFT-Eval、54 个近期公开来源。单 CPU 程序输出九个分位数，有数据构建脚本和逐数据集结果 | **首选的大规模预测检验**。需取得对应数据快照。General 是单一程序，Tailored 平均两份按数据集编写的程序。须同时报告原指标和概率评分 |
| [HL-AIO](https://github.com/M3rcyzzz/HL-AIO/blob/b50ac40bd3198215c75746a000050dcf01f6fe78/BENCHMARK.md) · 1 月 2 日创建 | [AIOGym2 固定版本](https://github.com/M3rcyzzz/AIOGym2/tree/fdfca4f07e1b3650806b6cdc1525cafca8309fd9)，11 条控制赛道，单一 HL 程序公开均分 62.84，另有机械机理留出集 | **首选的控制检验**。有漂移、并发故障、盲控和交接，符合在线辨识目标。完整复跑还需要 hflash-batch-v2-audited/1.0 官方归档，策略仓库只附报告和运行代码。须分开报安全性和恢复分 |
| [Microduck](https://github.com/joeldushouyu/microduck-heuristic-repair-test/tree/ad958ba62356bf3d98886f8129f7e361fb1317e3) · 1 月 1 日创建 | 起坐、拾取、行走 × 6 种变化 × 10 个初态，冻结代码、四次修复和评分脚本 | 很适合检验传感器与动力学变化。需要固定机器人资源及隔离执行环境。公开考试初态已知，冻结策略和允许四次修改的策略应分列 |
| [Robust MNIST](https://github.com/kayuksel/robust-mnist/tree/f6a203509d9b4d7872dda1ebbca9a87a0b82fbb6) · 1 月 2 日创建 | 1 万张图上的 42 种条件，另有 15 种 MNIST-C 扰动 | 可做校准和分布变化。各条件复用图片，不能当成独立数据集。需匹配特征和离线拟合权限 |
| [Heuristic Learning Applications](https://github.com/koriyoshi2041/heuristic-learning-applications/tree/b6a0f317b571f966db7bc4dea03db0bee1eeda7a) · 1 月 1 日创建 | 128 个实验，有数据说明及校验脚本 | 人类选择、装箱等值得单独测试。各题生成方法和指标不同，128 个实验没有统一总分 |
| [HLGym](https://github.com/gdsgzdx/hlgym) · 1 月 1 日创建 | Breakout、平衡、数字识别三个迷你任务，有源码约束和失败回放 | 适合冒烟测试。与 Atari57、标准 MuJoCo 分列 |
| [HL Index](https://github.com/yangalan123/HLIndex) 与 [OpenEnvision 目录](https://github.com/OpenEnvision/Awesome-Heuristic-Learning/blob/c356000f164f77370364a9deb0d2547c7803de11/research/benchmarks.csv) · 1 月 1–2 日创建 | 汇总已有结果或提供索引 | 注意重复统计 Atari57。目录还列出 [ControlHarbor](https://arxiv.org/abs/2611.16867) 13 个系统 44 题和 [Tian 的 Heuristic Bench](https://alantian.net/pub/tian2026heuristics/prez-talk/) 45 题，本轮仅核到二手目录，未计入可复跑结果 |

其他有用的对照包括 [GenesisBench 的 9 个任务包](https://github.com/benchflow-ai/GenesisBench/blob/d1989f7f23c8dc46e4971c31e6f1c794ddc87468/docs/learning-beyond-gradients-suite.md)（Atari57 一个包就有 342 个搜索槽、68.4 亿帧），[EvoPolicyGym 历史版 Core16](https://github.com/Linzwcs/EvoPolicyGym/tree/v0.1.0)（须匹配宿主验证与候选预算），[Puzzle HL](https://github.com/PzMNo1/puzzle-hl-bench)（图谱 60 道逻辑、7 道空间任务），[CodeAsModel-Bench](https://github.com/shangliy/code-as-model-bench)（17 项，含上下文老虎机和分布外物理）。这些套件的比较对象不同，不能与翁家翌原始代码混称一个基线。

## 一个方案能在六种非平稳环境里都赢吗？

**在这里重建的六个问题上可以。** [HLBench 第 28 题](https://github.com/hlbench/hlbench.github.io/blob/24495dc5c9d42c4bb9b4fa674492ec1d8fdfeb52/hlbench-v1.json)引用了 [koriyoshi2041 的非平稳老虎机实验](https://github.com/koriyoshi2041/heuristic-learning-experiments/tree/1eee18e784b768a96a762386da5f245502f4fa72/extensions/bandits)。上游公开了策略源码、成绩和日程来源。HLBench 自己也注明奖励流、臂顺序和变点细节可能不同。因此这里在同一个重建模拟器里重跑所有策略，不换算为 HLBench 排名。

[冻结提交 9c1bb92](https://github.com/chivee/ppl-heustic/commit/9c1bb920b2b34a4f9b0eeeac9ec9c7921ed1652e)先记录了[方法和判据](protocol.md)，再生成[评估种子](seeds.json)。每条流 20,000 步，动作只能使用臂数和本局过去选择得到的二元反馈。评价器才知道各臂的真实成功率。累计伪遗憾是每步最优成功率与所选臂成功率之差的总和，越低越好。

| 组别 | 不同流数 | W500 | Global | S160 | A2 | Belief | 均值领先 | 校正下限为正 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [固定日程，新奖励](results/fresh.csv.gz) | 6,144 | 337.99 | 230.46 | 190.87 | 180.34 | **113.25** | 24/24 | 24/24 |
| [换臂序、变点与概率](results/perturbed.csv.gz) | 1,536 | 338.15 | 227.07 | 191.80 | 180.82 | **115.27** | 24/24 | 24/24 |
| [公开种子编号重建](results/public.csv.gz) | 768 | 337.03 | 234.46 | 190.83 | 178.05 | **110.34** | 24/24 | 23/24 |

![六个问题上的伪遗憾减少量及区间](results/bandit.svg)

* 相对跨六题均值最好的固定对手 A2，主实验伪遗憾降低 **37.20%**，实际每局平均多获得 67.33 次奖励。逐流 5,231 胜、913 负。扰动组降低 **36.25%**，1,308 胜、228 负。
* 每个面板分别对 6 × 4 项构造双侧家族 95% 的 Bonferroni 正态近似区间。图中每行取该行表现最好的上游对手，所有对手都参与校正。主实验最窄的领先出现在 P3 对 Global，差 17.06，区间 [9.95, 24.17]。扰动组同一对照差 21.18，区间 [6.63, 35.73]。公开种子编号组同一对照区间为 [−4.08, 44.77]。
* [逐项表](results/bandit_table.csv)中 advantage、wins 从 Belief 角度计算。各 P 重用种子，all 行先在同一种子内对六个 P 平均，再统计输赢。不能把 all 行当作逐流胜率。公开原成绩的四项均值为 336.71、239.56、192.91、180.77，与重建组不同。
* 程序开发时已知六个日程的形状并试过多组参数。新种子检验新的奖励序列，扰动仍以同一组日程为中心。未覆盖上游 P6、P7 的随机变化、全新任务族或主动攻击。

### 什么决定了收益

[Belief](bandit/belief.hpp) 对保留的成功和失败计数使用 Jeffreys Beta 后验，以后验均值加 1.4 倍标准差进行探索。当前最强臂表现好时，可获增益小。奖励非常稀疏时，短暂重试难以提供信息。这两种情形都延长重访间隔。长期未访问的臂再次被选中时仅保留最近五次观测。另用均匀 Beta 先验积分得到边际似然，比较整段和分段模型，若最强对数证据超过 8，保留对应后段并清空其他臂的旧证据。

[上游代码](https://github.com/koriyoshi2041/heuristic-learning-experiments/blob/1eee18e784b768a96a762386da5f245502f4fa72/extensions/bandits/policies.hpp)也有 Thompson 采样、分段证据和重试。这里改变了行动指标、跨臂重置与重访规则。关闭变化检测后主实验均值从 113.25 升至 1,508.74，关闭年龄奖励和重访缩短记忆则升至 384.59。但在扰动 P5 上，关闭变化检测为 160.59，完整方案 161.16。消融说明这套决策组合有用，尚不能分离后验精度、探索强度、重置方式各自的因果贡献。

## HeurBench 的最终代码复核

使用[原评价器](https://github.com/Tastick0829/heurbench/blob/0fb481b1c6e05728a99d26fb6d9ce63e6468ac48/heurbench/core.py)公开的 test 划分。每个任务一个固定程序，覆盖三个阶段，共 456 个用例。CartPole 和 Grid 直接采用上游的 [PD 和 BFS](https://github.com/Tastick0829/heurbench/blob/0fb481b1c6e05728a99d26fb6d9ce63e6468ac48/heurbench/baselines.py)。[Dispatch](heur/dispatch.py) 只看当前可选作业和已观测的切换时间。尚有作业未到达时，对假设的未来作业和未知切换成本做 16 次共同采样。全部到达后用动态规划优化剩余顺序，多工种时限制搜索宽度。

| 任务与阶段 | 用例 | 固定程序 | 上游 15 份均值 | 上游逐阶段最好 | 关闭前瞻采样 |
|---|---:|---:|---:|---:|---:|
| 倒立摆三阶段 | 192 | 1 | 1 | 1 | — |
| 迷宫三阶段 | 192 | 1 | 1 | 1 | — |
| 经典调度 | 24 | 0.805933 | 0.805857 | 0.805933 | 0.805933 |
| 分批释放、加权 | 24 | 0.928202 | 0.924946 | 0.929005 | 0.927933 |
| 加上工种切换 | 24 | 0.843600 | 0.822292 | 0.844387 | 0.838709 |

按原协议的 final_test_mean，固定调度程序为 **0.859245**。逐阶段取最大值会选中不同程序。实际最好的单个上游程序 replay 第 2 次为 **0.858029**。对它逐例 22 胜、33 平、17 负，差 +0.001216，描述性区间 [−0.001205, +0.003637]。只关闭前瞻采样时均分 0.857525，差 +0.001720，区间 [−0.001092, +0.004533]。**两项都不足以证明可靠优势。** 区间按阶段分层，将每阶段配对差的均值方差相加再除以 9，取正态近似 95%。最强对手是看过成绩后选出的，未作选择校正。

新程序使用原 45 秒限制。复核 15 个归档调度程序时，和其他模拟并行导致一次 45 秒超时，随后仅对归档复核放宽至 240 秒，45 个阶段分数全部与原记录一致。公开分数已知，未复现原研究的三阶段编辑、反馈、调用成本或遗忘率。这个对照只说明最终程序的能力。

[固定程序逐例分数和公开记录](results/heur.csv) · [九项对照](results/heur_table.csv) · [归档调度逐例重放](results/dispatch_replay.csv) · [逐程序配对结果](results/dispatch_table.csv)

## 现有控制器能覆盖多少

[翁家翌的逐局数据](https://github.com/Trinkle23897/beating-neural-nets/blob/ddc91fccf671defefda8c1cdb3f2c64766b1ec75/results/mujoco-episodes.csv)有 11 × 256 条记录。核对任务、种子与回报后，Walker2d 的 256 条和 [Drive 正常组](../drive/results/nominal.csv)的种子、回报、步数逐条相同，均值 7406.50。InvertedPendulum 的 256 条也都达到 1000 分上限。其余任务没有本项目的可比结果。

对 [EZfan 审计实验一](https://github.com/EZfan/hl-policy-audit/blob/f01af16142d1988925ec2e78d6c61c03f7082082/scripts/run_exp1_ood.py) 只取 Walker2d，实跑默认扫描全部 24 行 × 10 种子 × 两程序。15 行均分更高、7 行相同、2 行更低。摩擦 1、质量 1、观测噪声 0、延迟 0 重复正常条件，去重后是 15 胜 4 平 2 负。质量 0.75 倍时少 181.73 分，噪声标准差 0.01 时少 628.04 分，后者 10 局全输。延迟 3 步虽多 0.43 分，两边均值仍低于零。新选档在 240 个 Drive 回合均未触发，不能把收益归给上轮质量后验。种子已公开，扫描只做外部诊断。

[逐局轨迹分数](results/walker.csv) · [条件表](results/walker_table.csv) · [评价适配器](walker.py)

## 大型基准下一步怎么选

**预测问题优先 HeurTS 的 54 个来源。** 我们核对了[逐来源记录](https://github.com/lixus7/HeurTS/blob/fc4ff10c41fcc76a75b2d58cd6258391ff99296a/results/tailored_programs.json)。相对 refined with almanac，Tailored 的 MASE 在 45 个来源更低，CRPS 在 47 个来源更低，两者同时改善只有 44 个。四个来源上两项方向相反，例如 set4_pvlive 的 MASE 增加 1.592%，CRPS 降低 4.510%。这是上游自身的对照。应按[原数据说明](https://github.com/lixus7/HeurTS/blob/fc4ff10c41fcc76a75b2d58cd6258391ff99296a/docs/guide.md)固定数据快照、历史截止、外部日历和预测时点，同时检验点预测与分布预测，特别保留出现分歧的来源。

**要检验概率估计能否改善控制，优先 AIOGym，其次 Microduck。** 在同一个执行器和安全限制下只换推断模块，将原始误差、动作改变比例、恢复分和事故率放在同一份逐局记录中。AIOGym 要先核实官方归档可用性。Microduck 可从已公开的冻结代码和六种反例做开发，另行保留新环境。两套都要把在线适应与允许改代码的多轮预算分开。

## 复现

从仓库根目录运行。统计和单元测试仅使用 Python 标准库。原始记录与汇总表一起保存。测试会从原始记录重新计算，并检查缺失、重复、区间校正和一个调度小例的穷举最优解。

```bash
python -m unittest survey.test_survey
python -m survey.analyze
python -m survey.chart
sha256sum --check --quiet survey/results.sha256
```

联网复跑默认缓存到 .lab/survey，按 [sources.csv](sources.csv) 和 [下载校验](reproduce.py) 锁定上游，逐字节比较运行结果。首次需要 curl，完整复跑建议逐条执行，避免其他仿真占用评价器的限时。HeurBench 会执行固定版本的外部 Python 程序，老虎机会编译上游 C++ 策略。可在独立环境运行。

```bash
python -m survey.reproduce audit
python -m survey.reproduce bandit
python -m survey.reproduce heur
python -m survey.reproduce walker
```

本次环境为 Linux、Python 3.12.14、GCC 14.2.0 的 C++17 与 OpenMP。标准库的随机分布实现可能随工具链变化。Walker 另需 [Drive 仿真环境](../drive/reproduce.md)，本次使用 NumPy 2.2.6、EnvPool 1.4.0、Gymnasium 1.2.3、MuJoCo 3.6.0。审计代码由上述脚本获取。仿真器的 [P0–P5 源定义](https://github.com/SMPyBandits/SMPyBandits/blob/89723f14fdb084a1b7a4a94cd1ba2996162a3882/SMPyBandits/configuration_nonstationary.py)单独固定，流生成与得分逻辑见 [run.cpp](bandit/run.cpp)。
