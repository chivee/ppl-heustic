# 复现与核对

以下命令从仓库根目录执行。实际环境为 Linux x86-64、Python 3.12.14、NumPy 2.2.6、EnvPool 1.4.0、Gymnasium 1.2.3 和 MuJoCo 3.6.0。公开基准通过 EnvPool 自带的 MuJoCo 运行。分布变化实验通过 Gymnasium 和独立安装的 MuJoCo 运行，二者的绝对分数不直接相减。

## 只核对已发布的结果

这部分只需要 Python 和 NumPy，不用模拟器。核验包括策略和评测文件摘要、随机密钥承诺、搜索中的每次变异与胜者、两套留出数据的种子和配对完整性，并重算校正区间。原始每行一个场景，含场景参数、种子及所有方法的回报和步数。仅新策略及其三个消融记录 filtered 和 dropped，其他方法的这两列是占位零值。filtered 统计至少一个通道使用位置预测的步数，dropped 只统计至少一个通道从使用预测切回观测的那一步。

```bash
work=$(mktemp -d)
sha256sum -c blind/frozen.sha256
python3 -m blind.score > "$work/scores.json"
diff -u blind/results/scores.json "$work/scores.json"
```

若要核对时间顺序，查看提交 `9a91e05` 的模型、`047b934` 的协议和 `6ab818d` 的密钥摘要。最后运行的统计脚本在 `5dc006f` 提交，此时盲测尚未揭晓。核对摘要时去除 key.txt 的末尾换行。所有发布结果都能从公开密钥重放，重新跑同一批数据不能作为新的盲测。

## 安装模拟器

本机已有 `/workspace/scratch/review/.venv` 和同级 `hl-policy-audit`。也可用 uv 在新目录重建。单独使用策略无需克隆审计项目，直接导入 [WalkerPolicy](model.md) 即可。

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
export PYTHONPATH="$PWD:$PWD/review:$work/audit/src"
export OPENBLAS_NUM_THREADS=1
"$py" -m unittest -v test_policy blind.test_observer blind.test_challenge blind.test_score
```

## 复跑单局或全部实验

随机面板 lane 从 0 到 59，trial 固定为零。搜索和攻击面板的 lane 从 0 到 5，需指定目标，trial 分别从 0 到 7 和从 0 到 2。下列单局回放会逐项检查结果是否完全一致。不同平台的浮点差异可能改变轨迹和后续搜索分支。

```bash
"$py" -m blind.replay random burst 0
"$py" -m blind.replay attack lag_bias 0 --target release --trial 0
"$py" -m blind.trace > "$work/trace.csv"
diff -u blind/results/trace.csv "$work/trace.csv"

# 两个留出面板及完整搜索
"$py" -m blind.run blind/results/key.txt "$work/rerun" --workers 4
cmp blind/results/episodes.jsonl "$work/rerun/episodes.jsonl"
"$py" -m blind.score "$work/rerun" > "$work/rerun/scores.json"
diff -u blind/results/scores.json "$work/rerun/scores.json"

# 使用原 HL 复现文档的 CPU 设置，仅用于公开基准
NPY_DISABLE_CPU_FEATURES=AVX512F "$py" -m blind.nominal > "$work/nominal.csv"
diff -u blind/results/nominal.csv "$work/nominal.csv"

# 旧面板的回归检查，不参与盲测
"$py" -m blind.audit > "$work/audit.csv"
diff -u blind/results/audit.csv "$work/audit.csv"
"$py" -m blind.audit "$work/audit.csv"
```

`blind.run` 只在输出目录不存在时运行。新实验应另建版本，先固定新策略和协议，使用 `python -m blind.run 私有文件路径` 生成新密钥和摘要，只把标准输出的摘要提交到新版本的 `blind/key.sha256`。保管好密钥，直至该次实验全部结束。

## 专攻新策略的反例与图表

```bash
"$py" -m blind.targeted --replay > "$work/targeted.json"
diff -u blind/results/targeted.json "$work/targeted.json"
"$py" -m blind.replay attack spikes 0 --target release --trial 1
# 可选，系统 Python 另需 matplotlib、NumPy 与 Noto Sans CJK
python3 -m blind.plot
```

`targeted.py` 的区间是事后描述性分析，按族分层，完整参数组为单位，重采样 20,000 次，随机种子 314159。加 `--replay` 时再用模拟器复跑九个可解反例的全部七个策略，逐项比较。追踪图只选随机面板的第一局。初次生成追踪文件时，`trace.py` 少接收了核验函数的一个返回值，已修正并核对整局回报和步数。原始测量、冻结策略、盲测脚本及主统计量未改动。
