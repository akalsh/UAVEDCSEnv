# 多无人机采集与共享充电：冻结实验

这里有两个不同的问题：**冻结策略与传统搜索的差距可以在哪里消除？把推理规则放到训练期能否改善策略？** 前者使用历史 ME2000 权重，后者比较同一物理修正下重训的两组权重。不要把两组对照互换。

[权重与数据索引](#权重与数据索引) · [复核与复跑](#复核与复跑) · [二维示例图：2026 第 0 例](results/uav/run_planar_01/plane_2026_0.png)

## 问题与口径

- [二维场景](uavedcs/envs/generator.py)：5.6 km × 5.6 km，中心基地 10 桩，四座公共站位于 `(±1400, ±1400)` m，每站 1 桩。10 架异构无人机服务 60 个点，60% 聚类、40% 均匀。2025 用于开发，2026 测试、2028 留出各 100 例。生成器按字段整批抽样，复核第 `i` 例须先 `generate_plane(100, seed=2026)` 再切片。
- [载荷与安全](uavedcs/envs/energy.py)：从基地满电空载出发，悬停服务完成后才获得载荷，只有基地卸货。功率近似为 `80 + 28*(empty + load)^1.5 + 0.04*v^3` W，飞行或服务用电为功率乘秒数除以 3600。接单后必须保有安全返航或撤至可返航站点的电量，另留 10% 储备。该合成模型未用实机数据标定，不模拟天气或避碰。
- [事件与充电](uavedcs/envs/events.py)：仅跳到下一真实事件；主动 Wait 不额外创造固定时长事件。实际到站后才排队，同刻低编号先入桩，[FIFO](uavedcs/envs/charging.py) 为批量张量操作。基地与公共站功率分别为 900、750 W，效率 0.9，充满后离开。基地卸货用时 15 秒；卸货时仍有未领取任务就请求充电。已开始的充电不可抢占，落地等待不计耗电。
- [策略](uavedcs/policy.py)：U4 按条件顺序派单，在电量充足且有任务可做时限制空等。基地直飞公共站须预留一个可执行的采集任务，预留不等于已领取。Escape 只对**已载货、位于采集点、不能直返基地、物理上不能接单但能去公共站**的无人机禁 Wait，不指定站点。此判断早于预留及同轮竞争排除；是可选策略规则，不改变环境物理掩码。
- [时钟](uavedcs/envs/env.py)：二维以最后一次正载荷卸货完成时刻 `delivery_s` 为时间目标；旧走廊使用 `system_s`，即全机安全返库且已启动活动全部结束的时刻。两者之差为 `tail_s`。评测不提前终止。M 只优化时间，ME 为 `0.5 × (时间秒数 / 1200 + 能耗 Wh / 650)`，能耗仅计飞行和服务。

**公共站确有物理和调度价值。** [二维可行性与交叉回放](results/uav/run_planar_01/)中，2026 有 92 例、2028 有 97 例至少包含一个连最有利的单客户基地往返也无法完成的任务。另在 M 目标下，按每站 10 桩规划却在 1 桩执行（`M_ten_one`），相对按 1 桩规划执行（`M_one_one`），交付时间分别增加 15.69% 和 15.74%。这是传统搜索内部对照，不是神经差距分解。

## 冻结策略的交付时间差距

原始二维 ME2000 + Escape 贪心，对照 [U5-CS](experiments/uav_stations.cpp) 的 `ME_one_one`。U5-CS 是有限预算启发式搜索，不是最优性证书。双方都按 ME 保留候选，以下报告的是交付时间分量，非等耗时推理比赛。

| 交付时间或差距减少量 | 2026 | 2028 |
|---|---:|---:|
| U4-Escape / U5-CS（秒） | 2508.33 / 1357.56 | 2526.96 / 1368.97 |
| 原始差距（相对 U5-CS） | 1150.77 s（84.77%） | 1158.00 s（84.59%） |
| S：仅改公共站 | 113.61 s（9.87%） | 125.14 s（10.81%） |
| F：再开放单机排序与架次切分 | 427.58 s（37.16%） | 421.46 s（36.40%） |
| X：再开放跨机任务分配 | 598.02 s（51.97%） | 598.42 s（51.68%） |
| X 后剩余差距 | 11.56 s（1.00%） | 12.98 s（1.12%） |

[双侧修复](experiments/uav_plane_repair.py)从各自真实航点出发，立即重派发 I 没有改变交付时间。每阶段每侧 9 个起点，每起点 120000 次提案，按全机队 FIFO 评分。S 固定去掉站点后的客户和基地序列，F 固定每机客户集合，X 才允许跨机转派或交换。若 `G` 是神经侧减传统侧，三项分别为 `GI−GS`、`GS−GF`、`GF−GX`。后续阶段仍可调整前面的决策，**份额取决于开放顺序，不是独立因果贡献**。传统搜索不使用主动 Wait 或连续公共站跳转。

- [逐例账本](results/uav/run_plane_repair_01/paired_cases.csv) · [分解及区间](results/uav/run_plane_repair_01/effects.csv) · [阶段均值](results/uav/run_plane_repair_01/means.csv)。`seed=0` 为传统侧，`avg` 为三种子聚合。X 阶段份额的配对 95% 区间为 50.20%–53.69% 和 50.00%–53.32%（四舍五入）。
- [加预算对照](results/uav/run_repair_budget_01/contrast.csv)：从相同 F 解出发，固定归属对照 F3 的提案数是 X 的三倍，实际求解用时也更长；X 相对这一对照仍多消除 594.18 / 595.45 秒差距。
- [容量反事实](results/uav/run_plane_repair_01/gaps.csv)：固定路线改用每站 10 桩，原始差距中的 112.59 / 123.51 秒消失。交付拖延是两种容量下最后交付时刻之差，瓶颈机可能更换，不是全机队排队秒数之和。此项与 S/F/X 重叠，不能重复相加。

## Escape 训练对照

早期训练暴露了 float32 边界问题：按加法通过接单判定，分两次扣除飞行与服务能耗后却可能没有合法撤离动作。现在接单与预留同时检查原判据和实际顺序扣电结果，不放宽储备。**两组均在修正后重训**，不把修正前模型当作训练对照。

同一 `U4_100.pt` 初始化，训练种子 101、202、303，各 2000 步，每步 16 个实例 × 4 条轨迹；Adam 学习率前 500 步从 `8e-5` 余弦降至 `1e-5`，之后固定。核对 6000 对实例哈希和学习率。两组均用 Escape 贪心评测，差值为训练开启减训练关闭，越小越好。

| 2000 步 | 仅推理用 Escape | 训练和推理均用 | 交付时间差（配对 95% 区间） | ME 相对变化 |
|---|---:|---:|---:|---:|
| 2026 | 2505.01 s | 2517.57 s | +12.56 s [−5.39, +30.74] | +0.31% |
| 2028 | 2525.99 s | 2527.37 s | +1.38 s [−21.03, +23.61] | +0.05% |

[配对结果](results/uav/run_escape_eval_02/paired.csv)和[逐种子结果](results/uav/run_escape_eval_02/per_seed.csv)均保留。交付和 ME 都未达到“两批改善至少 5% 且区间不跨零”的标准。移除推理约束后，训练开启组的原始贪心交付时间反而高约 76%。随机解码取共同随机数 71–74 四次均值，不挑最好一次。

两项实验均先在每个实例内平均三个训练种子，再对各批 100 个实例配对 Bootstrap 10000 次（NumPy RNG 42）。份额按均值之比计算，重采样时重算分母。区间不涵盖完整的训练种子不确定性。

## 权重与数据索引

以下路径相对 [`results/uav/`](results/uav/)。直接保存 223 份模型参数字典和 17 份动作张量，均非上游官方权重。`*_p1.pt`、`*_p3.pt` 是动作，不是模型。模型用 `torch.load(path, map_location='cpu', weights_only=True)` 后交给 `uavedcs.policy.build().load_state_dict(..., strict=True)`。不含 Adam、RNG 恢复状态，不能直接当作 `--resume` 文件。

| 用途 | 目录或示例 |
|---|---|
| 共同初始化、12/3 试验、规模及窗口 | [run_uav_01/U4_100.pt](results/uav/run_uav_01/U4_100.pt)、`run_scale_01`、`run_windows_01` |
| 走廊 M/ME、预算及早期退化 | `run_objectives_01`、`run_budget_01/{main,low}`、`run_eval_budget_02`、`run_curve_01`、`run_early_01`、`run_singleton_01` |
| 走廊传统搜索、队列与航程诊断 | `run_uav_search_01`、`run_search_2028`、`run_stations_02` 至 `04`、`run_congestion_01`、`run_breakdown_01`、`run_fixed_01` |
| 历史二维拆解起点 | [run_plane_train_01/main](results/uav/run_plane_train_01/main/)、`run_eval_plane_01`、`run_plane_probe_01`、`run_plane_escape_01` |
| 传统侧、双侧修复及加预算 | `run_planar_01`、`run_plane_repair_01`、`run_repair_budget_01` |
| 修正后配对试验 | [run_guard_control_01/main](results/uav/run_guard_control_01/main/)（关闭）、[run_escape_train_02/main](results/uav/run_escape_train_02/main/)（开启）、`run_escape_eval_02` |

二维权重命名 `ME_<训练种子>_<步数>.pt`；同目录 JSONL 为逐步记录。只归档正式运行，不包含中断试验、临时编译产物或主机日志。早期审计元数据中的上游本机路径改为 `$ROOT/src`。文件校验见 [SHA256SUMS](results/uav/SHA256SUMS)。

## 复核与复跑

在仓库根目录用 Bash、Python 3.12 运行，不加 `-O`。只核对文件和主要配对统计时仅需 NumPy 2.2.6：

```bash
python -I verify_uav.py
```

完整环境按 [依赖说明](REPRODUCE.md#2-准备外部依赖)安装 `requirements.txt`，将 PARCO 检出到 `$ROOT/src`，固定 `a118c704ff10539560578f886bce909ebfe55f94`。跳过下载和校验官方 HCVRP、OMDCPDP 权重的部分。编译测试和搜索用 g++、C++17、OpenMP；重新绘图用 Matplotlib 3.10.9。

```bash
export ROOT="$PWD/.deps" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -I -m unittest discover -s tests
# 只读物理回放，不需要外部模型；含单桩/十桩、独立事件堆和双侧约束检查
python -I experiments/uav_planar.py results/uav/run_planar_01 --audit
python -I verify_uav.py --routes
# 使用外部 PARCO 源码和仓库内三组 ME2000 权重，在 CPU 逐动作比对 1800 条轨迹
CUDA_VISIBLE_DEVICES='' python -I verify_uav.py --root "$ROOT"
```

重新搜索时在冻结目录中读取相对路径，所有输出写到新建的临时目录。以下命令不会重训：

```bash
repo="$PWD"
out=$(mktemp -d)
(
  cd results/uav
  python -I "$repo/experiments/uav_plane_repair.py" "$out/repair"
  python -I "$repo/experiments/audit_plane_repair.py" "$out/repair"
  python -I "$repo/experiments/uav_repair_budget.py" "$out/repair" "$out/budget"
)
# 可选：从头运行独立传统基线，而非上面使用的冻结初解
python -I experiments/uav_planar.py "$out/planar"
```

重新训练建议另用干净检出、单张 CUDA GPU 和 tmux，先设好 `$ROOT`。训练脚本从仓库根目录的 `run_uav_01` 读初始化，评测会审计新生成的完整优化器状态。下列命令使用新目录，不要把 `results/uav` 当作训练输出。历史权重应直接用于复核；当前安全判据与旧训练不同，不预期重新训练能逐位恢复历史轨迹。

```bash
set -e
mkdir run_uav_01
cp results/uav/run_uav_01/U4_100.pt run_uav_01/
python -I experiments/uav_plane_train.py "$ROOT" run_control
python -I experiments/uav_plane_train.py "$ROOT" run_escape --escape
CUDA_VISIBLE_DEVICES='' python -I experiments/uav_escape_eval.py "$ROOT" run_escape run_eval --control run_control
```
