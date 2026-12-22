# PARCO / HCVRP 复现指南

以下命令仅适用于阶段 0。无人机研究请使用 [UAV.md](UAV.md)，无需下载官方车辆模型。

所有命令从仓库根目录运行，使用 Bash 和 Python 3.12，保留断言（不用 `-O`）。`results/` 是冻结副本，**不要把它指定为训练输出目录**。训练和诊断脚本会以独占模式新建文件；完整复跑请使用干净的克隆。建议在 `tmux` 中顺序运行 GPU 任务。

## 1. 选择复核深度

- **仅核对已归档的结果**：按 [README](README.md) 运行 `python -I verify.py --routes`。只需 NumPy、pandas 和 g++。程序从 `results/` 读取 JSONL 与数值 NPZ，重建 11 张 CSV 并比对；不读取模型，也不会再次评估神经网络。
- **追踪官方动作**：完成第 2 节，然后运行第 3 节。可用 CPU。
- **重新训练、生成轨迹**：第 4–6 节需要 CUDA。原实验使用一张 Tesla V100-SXM2 16 GB，PyTorch 2.5.1、CUDA 12.4。跨硬件或版本不保证采样轨迹逐位相同。

## 2. 准备外部依赖

`requirements.txt` 记录实验环境的关键版本，不是完整传递依赖锁。以下示例使用 CUDA 12.4；已经为离线复核建立 `.venv` 时可直接激活。

```bash
set -e
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt

export ROOT="$PWD/.deps"
mkdir -p "$ROOT"
git clone https://github.com/ai4co/parco.git "$ROOT/src"
git -C "$ROOT/src" checkout --detach a118c704ff10539560578f886bce909ebfe55f94
for task in hcvrp omdcpdp; do
    mkdir "$ROOT/$task"
    curl -fL "https://huggingface.co/ai4co/parco/resolve/main/checkpoints/$task/parco.ckpt" \
        -o "$ROOT/$task/p.ckpt"
done
(
    cd "$ROOT"
    sha256sum -c <<'HASHES'
820ec654d63886ec6e7ad7a39f470eb49bb155596ed9b6dfa6a580bfc9a1844c  hcvrp/p.ckpt
9e5b847281f97d13d41d21ed7f3c051423bbf3cddc423e0471623746291891a1  omdcpdp/p.ckpt
HASHES
)
```

重新打开终端后，执行 `source .venv/bin/activate` 和 `export ROOT="$PWD/.deps"`。脚本通过 `$ROOT/src` 引入固定版本的 PARCO，无需再安装其他版本。权重提取依赖上述 Lightning 文件的具体结构；只加载张量并严格校验策略参数。不要替换为任意来源的 pickle 文件。

## 3. 官方完整策略与 CPU 小实验

```bash
python -I check.py "$ROOT" hcvrp:60:7:16:42:base hcvrp:1000:80:4:42:base omdcpdp:2000:100:4:42:base
```

参数为 `任务:节点数:智能体数:批量:种子:模式`。OMDCPDP 的 2000 个节点对应 1000 个取送对。`check.py` 调用完整策略并剔除已完成实例的填充轮次。其 `hung*` 仅是早期探针，不用于正式合法性比较。

可选的 CPU 对照：固定 60/7 训练 200 步，8 个实例 × 4 条轨迹。`--seed-before-env` 在构建环境前设种子；不带该参数时在构建后设置。环境构造本身会改变随机数状态，故两套数据不能混合。

```bash
for pair in 'E0 0' 'E1 101' 'E1 202' 'E1 303' 'E3 101' 'E3 202' 'E3 303'; do
    read -r arm seed <<< "$pair"
    python -I rerun.py "$ROOT" run1 "$arm" "$seed" --seed-before-env
    python -I rerun.py "$ROOT" run1 "$arm" "$seed" --eval-only
    python -I rerun.py "$ROOT" run1 "$arm" "$seed" --eval-only --seed-before-env --legal-only
done
python -I summarize.py run1 2026_before > paired2026.csv
python -I summarize.py run1 2026 > paired_after.csv
```

`A` 随机序贪心（3 次先按实例平均），`B` 固定序贪心，`D` 独立贪心后处理冲突。**旧 `C` 使用有限掩码，在匹配不可行时可能分到其他车辆的仓库槽位**。保留这些行是为了追溯问题，而非作为合法结果。修正后的 CPU 记录为 `results/run1/*_before_legal.jsonl`。

## 4. 多尺度 E1 / E3 与对照

```bash
set -e
for seed in 101 202 303; do
    for arm in E3 E1; do
        python -I gpu_run.py "$ROOT" v100_01 "$arm" "$seed"
    done
done
python -I gpu_run.py "$ROOT" v100_01 E0 0
python -I diag_v100/curve.py "$ROOT" v100_01
python -I diag_v100/compare.py "$ROOT" v100_01
for test in 2026 2027; do
    python -I diag_v100/probe.py "$ROOT" v100_01 "$test"
done
python -I diag_v100/summarize.py
python -I diag_v100/gaps.py
```

- E0 不训练。E1、E3 均从同一官方权重开始，训练期禁止有可行客户的在库车辆主动自环。E1 独立采样、highprob 处理冲突，保留原提议的 log-prob；E3 每轮按随机车辆顺序，屏蔽已经分配的客户，记录条件采样的 log-prob。
- 每种子 2000 步，每步 16 个实例 × 4 条轨迹；客户数 60–100，车辆数 3–7。Adam，学习率从 1.5e-4 余弦退火至 2e-5，梯度范数上限 1。共享实例内平均回报基线；不是完整的官方 SymNCO 训练流程。
- `orig` 使用原仓库权限与 highprob。`legal` 是硬 Anti-Idling + 合法 Hungarian；如果客户不够，允许在库车辆以极高代价使用自身仓库兜底。`relax` 恢复原仓库权限，仍严格禁止非法客户与其他车辆仓库。训练中 E3 不使用 Hungarian。
- 正式测试先设种子 2026 再建环境，每种规模固定 100 个实例，10 个一批。`steps` 在部分原始批记录中是批次最大长度；报告轮数使用逐实例 `lengths`。

## 5. E5 / E6 与同解码器 E3 重评

必须保留第 4 节生成的 `v100_01/` 及 `diag_v100/compare.jsonl`。E3 只重评；E5/E6 从官方权重训练，并逐步与 E3 的输入摘要配对。

```bash
for seed in 101 202 303; do
    for arm in E3 E5 E6; do
        python -I territory_run.py "$ROOT" territory_v100_01 "$arm" "$seed"
    done
done
python -I territory_summary.py territory_v100_01
```

快速检查可在第 4 节后单独运行 `python -I territory_run.py "$ROOT" territory_check E6 101 --check`。此检查包含零初始化的动作一致性、初始梯度、三步训练和两种解码的 60/7 评测。

E5 把累计已服务客户的质心偏移投影到通信前上下文，返库不清空。E6 再以可学习门控制相对其他车辆质心的客户偏置，要求至少两个智能体。推理必须调用 `diag_v100/common.py` 的 `rollout` 更新记忆，不能直接用上游 `forward` 代替。`owners` 的形状为 `[100, N]`，元素是从 0 开始的车辆编号；`knn5` 是近邻同车百分比。

## 6. 空间诊断与路线修复

```bash
g++ -std=c++17 -O3 -fPIC -shared diag_v100/spatial.cpp -o diag_v100/spatial.so
cp diag_v100/spatial.so diag_v100/repair.so
python -I diag_v100/route_diag.py "$ROOT" v100_01 2026
python -I diag_v100/route_diag.py "$ROOT" v100_01 2028 --holdout
for test in 2026 2028; do
    python -I diag_v100/spatial_eval.py "$test"
done
python -I diag_v100/export_repair.py 2026 2028
python -I diag_v100/spatial_stats.py
```

只对可信轨迹使用 C++ 接口。`data_*.npz` 保存仓库、坐标、速度、容量和需求；`trace_*.npz` 中 `a0`–`a9` 是 10 批动作。按真实返库切分趟次，忽略原地重复并补上末次返库。离线验算独立核查客户归属、访问顺序、容量、总距离和 Makespan。导出路线可从轨迹生成，不重复归档。

`order` 为单趟重排，`same` 允许同车跨趟重组，`swap` 允许跨趟交换但不改变各趟客户数，`fleet` 为联合修复。`swap` 是独立分支，不是叠加在 `same` 之后。2026 另测单步距离偏置，2028 只评估锁定对照。差距消除率为 `1 − (E3修复后 − E0修复后) / (E3原始 − E0原始)`，用总距离均值计算。
