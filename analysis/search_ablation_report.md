# 搜索消融窄范围返工报告（单种子 CPU 预试验）

本报告对应 `implement-paired-search-pilot` 单一 Stage。只改动了 `analysis/search_ablation.py`、`analysis/run_search_ablation.py`、`tests/test_search_ablation.py` 和本文件；生产入口与旧结果目录未改动。

## 1. 实现与假设

假设：A 指加载 `--train-frames` 预训练权重的冻结策略；A0 指与 A 使用同一构造种子、但未加载预训练权重的配对初始化；B 为独立公平硬币候选；C 为固定局部位、单比特爬山。所有方法沿用原 `select_action` 与 `OracleScorer`，只在调用层控制预算和快照。

改动要点：

1. `analysis/search_ablation.py`：预算仪表在每次真实评分批次返回后记录 `perf_counter` 相对决策起点的时间、累计实际评价数和当时最好 G1；不批内插值，缓存命中批次也保留 `seconds` 但 `scored=false`。统计覆盖 search/climb/fallback。修正 A 的 `valid_bits_per_bs` 为逐站有效位数，`candidate_caps` 随之逐站计算。
2. `analysis/run_search_ablation.py`：新增实测外生轨迹预生成与逐帧回放；新增共同快照固定态回放（独立 MTD 推进、深拷贝环境、四方法各自缓存、A 冻结、A0 配对初始化、逐态 oracle 枚举）；闭环按 (seed, load, budget) 组轮换方法顺序，固定态按状态轮换；manifest 和固定态 JSON/NPZ 保存种子、外生哈希、状态哈希和时间轨迹。
3. 热身使用独立环境且显式恢复实测 RNG；实测信道在 agent 构造前由 `build_exogenous_tape` 预生成，逐帧恢复 RNG 后生成并校验一致，因此搜索与训练不会改变信道。

## 2. 复跑命令

在项目根目录执行：

```bash
/home/hp/miniconda3/envs/sagin/bin/python -B -m unittest tests.test_search_ablation -v

rm -rf /tmp/lda-search-ablation-rework-pilot
/home/hp/miniconda3/envs/sagin/bin/python -B -m analysis.run_search_ablation --output /tmp/lda-search-ablation-rework-pilot --frames 8 --warmup 1 --seeds 101 --train-seeds 7101 --policy-seed 42 --loads default high step --budgets 8 --methods A A0 B C --train-frames 18 --i 2 --j 3 --hidden-dim 32 --rounds 3 --climb-passes 8 --search-seed 202405 --max-oracle-bits 8 --device cpu --replay both
```

原始数据只写入新的 `/tmp` 目录。注意：本 Worker 的 `/tmp` 是每次 shell 调用独立的 tmpfs，命令结束后原始 JSON/NPZ 不会跨调用保留；下表数字来自同一次调用内生成的 `/tmp/lda-search-ablation-rework-pilot`。Manager 按上面命令可独立重建同样的目录。

## 3. 配置与测量口径

| 项 | 值 |
|---|---|
| 环境种子 / 训练种子 / 策略种子 | 101 / 7101 / 42 |
| 负载 | default, high, step |
| 帧数 / 每帧预算 / 热身帧 | 8 / 8 / 1 |
| 拓扑 / 网络宽度 / 预训练帧 | 2 BS × 3 UE / 32 / 18 |
| 坐标轮数 / 爬坡 pass / oracle 位上限 | 3 / 8 / 8 |
| 设备 | CPU（未启动 GPU、未提交、未推送） |

- 决策时间：`select_action` 调用前后的 `perf_counter` 差，包含候选生成、评分、兜底和仪表记录开销；不含 oracle 评分、训练和 `env.step`。
- 每批时间：`SearchBudgetMixin._evaluate_joint_candidates` 完成一次真实评分批次后，相对本帧 `select_action` 起点的 `perf_counter` 差；同一批内没有插值点。`used_after` 是累计实际评分数，`best_after` 是当时已评价动作的最好 G1。
- 预算只对新评分规范动作计费；缓存命中不计费；search 预留最多 2 次给 fallback。本次复验脚本对每行检查 `used <= budget` 与 `used = search_used + fallback_used + climb_used`。
- 固定态快照在 `env.prepare_frame()` 之后深拷贝；oracle 和每个方法各拿一个副本；四种方法在同一状态看到相同队列、能量、旧任务账本、负载和信道。
- 闭环方法顺序按 (environment_seed, load, budget) 组轮换；固定态按状态索引轮换。

固定态 `fixed/fixed_states.json` 每行保存：`state_index`、`state_hash`、`exogenous_hash`、`workload_hash`、`channel_hash`、`initial_G1`、`final_G1`、`oracle_G1`/`oracle_gap`/`oracle_actions`/`oracle_seconds`、`used`/`search_used`/`fallback_used`/`climb_used`、`decision_seconds`、`timing`、`timeline_seconds`、`timeline_used`、`timeline_best_G1`、方法首末参数哈希、`frozen`、`candidate_counts`/`candidate_caps`/`valid_bits_per_bs`。`fixed/fixed_traces.npz` 把同样的 per-state 数组和展平的 `batch_seconds`/`batch_used`/`batch_best`/`batch_state`/`batch_method`（配 `batch_offset`）一起落盘；`manifest.json` 另存种子、参数、源码哈希和配对检查。

## 4. 固定态共同快照结果

每格为 8 个状态的均值；G1 越小越好；“gap” = 方法最终 G1 − 同状态 oracle 最优 G1。

| 负载 | 方法 | 初始 G1 | 最终 G1 | oracle 最优 | gap | 实际评价数 | 决策 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| default | A | -0.310616 | -0.343541 | -0.366198 | 0.022657 | 7.000 | 86.76 |
| default | A0 | -0.290771 | -0.346308 | -0.366198 | 0.019889 | 7.000 | 88.17 |
| default | B | -0.323465 | -0.342780 | -0.366198 | 0.023418 | 7.875 | 114.16 |
| default | C | -0.290771 | -0.362608 | -0.366198 | 0.003590 | 7.875 | 203.64 |
| high | A | 2.061778 | 1.957077 | 1.918415 | 0.038661 | 7.000 | 361.85 |
| high | A0 | 2.085002 | 1.956530 | 1.918415 | 0.038114 | 7.000 | 377.30 |
| high | B | 1.985558 | 1.928976 | 1.918415 | 0.010561 | 7.875 | 299.49 |
| high | C | 2.091377 | 1.929301 | 1.918415 | 0.010885 | 7.875 | 327.72 |
| step | A | 0.864493 | 0.814042 | 0.778089 | 0.035953 | 7.000 | 213.82 |
| step | A0 | 0.885393 | 0.811274 | 0.778089 | 0.033185 | 7.000 | 215.23 |
| step | B | 0.822167 | 0.795076 | 0.778089 | 0.016987 | 7.875 | 242.21 |
| step | C | 0.885393 | 0.783720 | 0.778089 | 0.005631 | 7.875 | 287.20 |

逐方法汇总（3 个负载 × 8 状态）：

| 方法 | 初始 G1 | 最终 G1 | oracle 最优 | gap | 实际评价数 | 决策 ms | 冻结 | 预算越界行 |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| A | 0.871885 | 0.809192 | 0.776769 | 0.032424 | 7.000 | 220.81 | True | 0 |
| A0 | 0.893208 | 0.807165 | 0.776769 | 0.030396 | 7.000 | 226.90 | True | 0 |
| B | 0.828087 | 0.793757 | 0.776769 | 0.016988 | 7.875 | 218.62 | True | 0 |
| C | 0.895333 | 0.783471 | 0.776769 | 0.006702 | 7.875 | 272.85 | True | 0 |

本预试验的 24 个固定态中 A 的 `valid_bits_per_bs` 均为 `(3, 3)`；单测使用不对称负载 `[[1e6, 12e6, 12e6], [12e6, 1e6, 1e6]]` 验证了逐站 `(2, 1)`、`candidate_caps=[5, 3]`，因此旧实现里“总有效位数重复到每站”的错误不会在本表掩盖。

## 5. 独立队列闭环结果

| 负载 | 方法 | 时延惩罚 | 平均队列 Mbit | 决策 ms/帧 | 平均评价数 | oracle gap | 能量超预算站帧 |
|---|---|---:|---:|---:|---:|---:|---:|
| default | A | 0.86645 | 0.00000 | 62.50 | 7.00 | 0.000339 | 3 |
| default | A0 | 0.90578 | 0.00000 | 64.09 | 7.00 | 0.000423 | 3 |
| default | B | 0.99661 | 0.00000 | 92.09 | 7.88 | 0.006337 | 6 |
| default | C | 0.92646 | 0.00000 | 148.45 | 7.38 | 0.001049 | 3 |
| high | A | 2.03266 | 0.89259 | 347.41 | 7.00 | 0.002960 | 6 |
| high | A0 | 1.78753 | 0.00000 | 346.06 | 7.00 | 0.004051 | 7 |
| high | B | 3.19547 | 2.79717 | 283.68 | 7.88 | 0.023759 | 9 |
| high | C | 1.63755 | 0.00000 | 293.65 | 7.62 | 0.000061 | 7 |
| step | A | 1.32276 | 0.32794 | 180.82 | 7.00 | 0.001249 | 5 |
| step | A0 | 1.35638 | 0.00000 | 178.68 | 7.00 | 0.000539 | 5 |
| step | B | 1.47780 | 0.31074 | 212.84 | 7.88 | 0.005653 | 6 |
| step | C | 1.40115 | 0.00000 | 230.75 | 7.50 | 0.000203 | 5 |

闭环中 A 仍启用原在线训练路径，A0 保持冻结；但 8 帧未达到 `min_samples=16`，所以本次 A 的 `online_updates=0`，闭环表比较的是“预训练权重 A vs 未训练初始化 A0”，不是“训练 vs 不训练”的长期差异。补充闭合检查（同一配置，仅 `--replay closed --loads default`）显示：A `online_updates=0`、最终参数哈希 `8de926a187f8…`（等于预训练 final），A0 `online_updates=0`、最终参数哈希 `1381d904912a…`（等于预训练 initial），B/C 无网络。固定态回放另行验证了冻结：A/A0 首末哈希一致，A 与 A0 首哈希不同。注意本轮使用修正后的实测信道回放，因此闭环数值与返工前 README 的旧单种子数字不可直接比较。

## 6. 验收检查与实测数字

| 检查 | 结果 |
|---|---|
| 测试套件 | 通过，14 tests，77.3 s |
| 固定态共同快照状态数 | 24（3 负载 × 8 帧） |
| 固定态方法×状态覆盖 | 96 / 96（24 states × 4 methods），无缺行 |
| 外生哈希同态不一致 | 0 |
| 状态哈希同态不一致 | 0 |
| oracle 参考最优同态不一致 | 0 |
| 时间轨迹单调性违反 | 0 |
| 固定态预算越界行 | 0 |
| 账本不一致行 | 0 |
| 冻结权重变化行 | 0 |
| A0 配对初始化匹配预训练 initial | True |
| A 逐站 cap 元数据不一致行 | 0 |
| A 的 `valid_bits_per_bs` 分布 | {(3, 3): 24} |
| 实际评分批次 / 纯缓存批次 / 其中 fallback 批次 | 354 / 69 / 93 |
| 时间轨迹点数 / 单行最多批次数 | 423 / 13 |
| 固定态最大实际评价数 / 预算 | 8 / 8 |
| 固定态最大单批完成时间 | 0.657636 s |
| 闭环配对帧数 / 外生不一致 | 24 / 0 |
| 闭环 online_updates（A/A0/B/C） | 0 / 0 / 0 / 0（8 帧 < min_samples=16） |
| pilot 命令总时长（闭环 + 固定态） | 280.8 s |

预训练：

- gradient updates = 6，frames = 18，seconds = 1.26
- initial hash = `1381d904912af3e425f8704d0295b8f00bd78303bde746c05dc1246392cf8752`
- final hash   = `8de926a187f82ccd926b77eed74d6133de5715008c7658d6bb740f83402d526c`
- pretrain channel hash = `2900ea0c5fac6e0e113d414c9ac8f3649d0deb3ceeded670d5e7cbc854c91217`

源码/测试哈希（manifest 记录完整值，这里给出前 12 位）：

| 文件 | sha256 前 12 位 |
|---|---|
| `analysis/search_ablation.py` | `2acaef77cab7` |
| `analysis/run_search_ablation.py` | `f6ad9c43fa86` |
| `tests/test_search_ablation.py` | `896cfd52f4dd` |

## 7. 改动文件与规模

| 文件 | 改动内容 | 行数（返工前→后） |
|---|---|---:|
| `analysis/search_ablation.py` | 批次完成时间戳、累计评价数、当时最好 G1；A 逐站有效位/caps | 473→488（+15） |
| `analysis/run_search_ablation.py` | 外生 tape、共同快照固定态回放、方法轮换、manifest/JSON/NPZ | 387→727（+340） |
| `tests/test_search_ablation.py` | 5 个新回归测试（测试总数 9→14） | 174→308（+134） |
| `analysis/search_ablation_report.md` | 本报告 | 0→156（+156） |
| **合计** | **4 个授权文件** | **+645 净行** |

以上是相对返工前快照的净行数变化；多处为替换式修改，真实 diff 还包含少量删除行。四个文件在当前工作区均未被 Git 跟踪，无法用 `git diff` 直接展示相对基线；因此用原始行数与最终行数核对，并逐个检查了改动块。未修改生产入口、旧结果目录或其他文件。

## 8. 局限与未覆盖项

- 仅 1 个环境种子、1 个训练种子、8 帧、2 BS × 3 UE、CPU；不能据此做多种子显著性结论，也不能替代正式 GPU 实验。
- oracle 在 6 个可卸载位上枚举 64 个完整动作（上限 8 位）；更大拓扑需要显式放宽上限。
- 固定态轨迹来自 MTD 独立推进，只代表该策略访问到的状态分布；不是全状态空间覆盖。
- 固定态 A 使用同一预训练权重冻结，A0 为配对未训练初始化；A 的 `delta_t` 在新实例中重置为 `delta_init=0.5`，未从预训练状态恢复（与既有回放脚本一致），这是策略超参数而非权重。
- CPU 计时受宿主负载影响；每批时间包含 Python 记账开销，适合相对比较，不适合绝对性能结论。
- 本 Worker 的 `/tmp` 为单次 shell 私有 tmpfs，原始 JSON/NPZ 未跨命令保留；报告中的数字和校验均来自同一命令内的实际产物，命令可完整重建。
- 未启动正式 GPU、未修改生产代码或旧结果、未提交/推送。


---

# 第二部分：多种子正式阶段（Stage `timed-multiseed-analysis`）

## 9. 正式预注册：由 pilot 实测时间确定规模

### 9.1 授权边界与执行状态

本 Stage 的硬写范围为 `analysis/search_ablation_report.md`（仅就地写入）。生产代码、`analysis/run_search_ablation.py`、测试、`results/` 和旧结果目录均未改动。实验原始输出按 runner 的约束写到仓库外；本报告只保留可复核的汇总与命令。

宿主正式 GPU 的预检在本 Worker 上下文中被阻断：

```text
$ set -a; . systemd/formal-gpu.env; set +a
$ bash scripts/formal_gpu_gate
Formal GPU gate: BLOCKED - nvidia-smi cannot query the expected GPU GPU-9bd37703-4d1f-1565-6e12-6630229223e5
```

同一上下文中的诊断：`nvidia-smi -L` 返回 rc=9（无法与驱动通信）；`/dev/nvidiactl` 与 `/dev/nvidia0` 不存在；`torch.cuda.is_available()` 为 `False`，并报告 `Can't initialize NVML`。这是沙箱的设备/驱动可见性限制，不能据此推断宿主 4090 或正式服务不可用。按 `AGENTS.md`，不用 CPU 静默替代正式 GPU 运行；因此**本 Stage 没有产生正式 GPU 结果**。第 9.4 节给出由 Manager 在宿主直接执行的命令，第 10 节另行给出明确标注为非正式的 CPU 多种子复现。

### 9.2 从 pilot 实测时间推导正式规模

| 实测项 | 值 | 推导 |
|---|---:|---|
| 固定态：1 seed × 3 负载 × 8 帧，4 方法 + oracle + 预训练 18 帧 | 66.81 s | 24 个状态，扣除预训练后 2.73 s/状态 |
| 闭环：1 seed × 3 负载 × 8 帧 × 4 方法，budget 8 | 19.44 s | 0.203 s/方法帧；2.43 s/种子帧（3 负载 × 4 方法） |
| 预训练：18 帧 / 6 次更新 | 1.27–1.33 s | 约 0.07 s/帧 |
| oracle：单状态 64 个完整动作 | 0.55 s（96 帧均值） | 2 BS × 3 UE，最多 8 位 |
| 旧 pilot 闭环 + 固定态总墙钟 | 280.8 s | 并发 review 负载下测得，不作为规模基准 |

据此外推 1 个种子、16 帧、3 负载、budget 8、固定态 + 闭环：

```text
T_seed ≈ 16 × (3 × 2.73 + 2.43) + 2.3 ≈ 172 s
T_core(5 seeds) ≈ 5 × 172 + 启动开销 ≈ 15 min
```

budget 32 会让固定态的搜索批数和闭环决策变长。按固定态 3×、闭环 2.5× 的保守倍数，

```text
T_budget32(5 seeds) ≈ 5 × [16 × (3 × 8.18 + 3 × 4 × 0.506) + 2.3] ≈ 41 min
```

因此正式阶段拆成两个块，而不是把两个预算混在一次运行里：核心块 budget 8 预计约 15 min；扩展块 budget 32 预计约 41 min，只有在核心块墙钟 ≤ 20 min 且 1 个种子的 budget-32 试跑可外推到 ≤ 25 min 时才启动。GPU 对 4090 上的网络前向可能更快，但 TCOPQ/资源求解、oracle 和 Python 记账仍主要是 CPU 路径；上述 CPU 标定值作为保守上界。正式核心块预声明墙钟上限 35 min；超过则保留已完成的种子组并报告部分结果，不删除已完成种子、不临时改预算。

### 9.3 预注册的种子、预算、负载与训练计划

| 项 | 正式核心（预注册） | 扩展（时间门控） |
|---|---|---|
| 环境种子 | `101 202 303 404 505` | 同核心 |
| 训练种子（逐环境配对） | `7101 7202 7303 7404 7505` | 同核心 |
| 策略种子 / 搜索种子 | `42` / `202405` | 同核心 |
| 负载 | `default high step` | 同核心 |
| 帧数 / 热身帧 | `16 / 1` | `16 / 1` |
| 每帧预算 | `8` | `32` |
| 方法 | `A A0 B C` | 同核心 |
| 预训练帧数 | `32`（每个训练种子） | 同核心 |
| 拓扑 / 网络宽度 | 2 BS × 3 UE / 32 | 同核心 |
| 坐标轮数 / 爬坡 pass / oracle 位上限 | 3 / 8 / 8 | 同核心 |
| 回放 | `both`（闭环 + 共同快照固定态） | 同核心 |
| 设备 | `cuda`，固定 UUID | 同核心 |
| 预计墙钟 | 约 15 min | 约 41 min，受门控 |

选择理由与边界：

- **5 个环境种子 + 5 个配对训练种子**：给出每个种子的点值和 min–max，并可用 4 自由度 t 区间作描述性汇总；这不是功效分析，也不做显著性声明。种子在运行前固定，不因结果增删。
- **16 帧**：`step` 负载在第 8 帧切换；切换后有 8 个后段帧，前段取 3 帧，满足现有 `within_5pct_last3` 恢复判据的窗口。pilot 的 8 帧只有 4 个后段帧，无法判定恢复，因此不作为恢复结论。
- **预算 8 为核心**：pilot 中 A/A0 用满 7 次（预留 2 次给 fallback），B 用 7.875 次，8 是绑定且可比的预算。预算 32 只作为独立扩展块，检验质量-计数曲线是否继续上升，不与核心块合并统计。
- **训练计划**：每个训练种子独立预训练 32 帧；18 帧 pilot 只有 6 次更新，32 帧预计 34 次（每 BS 17 次）。闭环 16 帧中 A 的 `min_samples=16` 只在第 16 帧满足，预计每个 BS 1 次在线更新（共 2 次）；A0 为同一构造种子的未训练配对初始化并全程冻结；B/C 无网络。实际更新数和训练秒数由 manifest/summary 报告。
- **固定策略种子 42**：本设计覆盖环境和训练种子变化，不覆盖策略初始化变化；因此区间应解释为“策略种子 42 条件下”的种子间变异。扩展到多个策略种子需要改 runner 的配对接口，超出本 Stage 的只读报告范围，列为下一步。

预注册分析口径：

- 固定态主终点：最终 oracle gap；次终点：初始 gap、回补量（初始 gap − 最终 gap）、回补比例、实际评价数、决策时间；配对差值以同种子 A 为参照。
- 闭环主终点：时延惩罚；次终点：终端队列、队列回补、能量超预算站帧、决策时间、`step` 恢复状态。
- 质量-计数曲线：对每个状态/方法，取 `used <= k` 的最后一个已完成批次，`k ∈ {0,1,2,4,8,16,32}`；不批内插值。质量-时间曲线同理，取 `seconds <= t` 的最后一个完成批次。
- 区间：逐种子点值、均值、min–max、`mean ± t_{0.975,4}·sd/√5`（仅描述）。不因区间宽而丢弃种子，不做可选停止。

### 9.4 宿主可直接执行的命令

核心块（在项目根目录，宿主执行；输出必须写到仓库外）：

```bash
cd /home/hp/projects/LDA/Undergraduate-Thesis-Research-Record
set -a; . systemd/formal-gpu.env; set +a
bash scripts/formal_gpu_gate

OUT=/home/hp/lda-formal/search_ablation/core-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$(dirname "$OUT")"
"$PYTHON_BIN" -B -m analysis.run_search_ablation \
  --output "$OUT" --frames 16 --warmup 1 \
  --seeds 101 202 303 404 505 \
  --train-seeds 7101 7202 7303 7404 7505 \
  --policy-seed 42 --loads default high step --budgets 8 \
  --methods A A0 B C --train-frames 32 --i 2 --j 3 --hidden-dim 32 \
  --rounds 3 --climb-passes 8 --search-seed 202405 --max-oracle-bits 8 \
  --device cuda --replay both
echo "CORE_OUT=$OUT"
```

扩展块只有在 9.2 的时间门控通过后才执行；把 `--budgets 8` 换成 `--budgets 32`，并使用新的 `OUT` 目录（runner 拒绝复用已有目录）。

逐种子汇总（在核心块 `OUT` 已生成后执行；只读原始产物，写 `$OUT/analysis/`）：

```bash
"$PYTHON_BIN" - "$OUT" <<'PY'
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])
(out / 'analysis').mkdir(exist_ok=True)
fixed = json.loads((out / 'fixed' / 'fixed_states.json').read_text())
groups = defaultdict(list)
for row in fixed:
    groups[(row['environment_seed'], row['method'])].append(row)

fixed_csv = out / 'analysis' / 'fixed_per_seed.csv'
with fixed_csv.open('w', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(['seed', 'method', 'states', 'initial_g1', 'final_g1',
                     'oracle_g1', 'initial_gap', 'final_gap', 'recovered_gap',
                     'recovery_fraction', 'used_mean', 'decision_ms_mean',
                     'fallback_used_mean'])
    for (seed, method), rows in sorted(groups.items()):
        initial = np.mean([r['initial_G1'] for r in rows])
        final = np.mean([r['final_G1'] for r in rows])
        oracle = np.mean([r['oracle_G1'] for r in rows])
        initial_gap = np.mean([r['initial_G1'] - r['oracle_G1'] for r in rows])
        final_gap = np.mean([r['oracle_gap'] for r in rows])
        recovered = initial_gap - final_gap
        fraction = recovered / initial_gap if initial_gap > 0 else float('nan')
        writer.writerow([seed, method, len(rows), f'{initial:.6f}',
                         f'{final:.6f}', f'{oracle:.6f}', f'{initial_gap:.6f}',
                         f'{final_gap:.6f}', f'{recovered:.6f}',
                         f'{fraction:.4f}',
                         f"{np.mean([r['used'] for r in rows]):.3f}",
                         f"{1000 * np.mean([r['decision_seconds'] for r in rows]):.2f}",
                         f"{np.mean([r['fallback_used'] for r in rows]):.3f}"])

closed = json.loads((out / 'summary.json').read_text())
closed_csv = out / 'analysis' / 'closed_per_seed.csv'
with closed_csv.open('w', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(['seed', 'method', 'load', 'delay', 'queue_terminal_mbit',
                     'g1_mean', 'decision_ms', 'over_budget_node_frames',
                     'recovery', 'online_updates', 'pretrain_seconds'])
    for r in closed:
        writer.writerow([r['environment_seed'], r['method'], r['load'],
                         f"{r['delay_mean']:.6f}",
                         f"{r['queue_terminal_mbit']:.6f}",
                         f"{r['G1_mean']:.6f}",
                         f"{1000 * r['decision_seconds_mean']:.2f}",
                         r['over_budget_node_frames'], r['recovery'],
                         r['online_updates'],
                         f"{r.get('pretrain_seconds', 0.0):.3f}"])

manifest = json.loads((out / 'manifest.json').read_text())
print('WROTE', fixed_csv.parent)
print({k: manifest.get(k) for k in (
    'closed_loop_rows', 'fixed_state_rows', 'paired_exogenous_frames',
    'paired_exogenous_mismatches', 'fixed_paired_exogenous_mismatches',
    'fixed_oracle_reference_mismatches', 'status')})
PY
```

### 9.5 非正式 CPU 多种子复现

由于 9.1 的 gate 阻断，本 Worker 用与 9.3 核心块**完全相同**的种子、负载、帧数、预算、训练计划和回放方式，在 CPU 上跑了 5 个种子；唯一差异是 `--device cpu`。原始输出同样在本次 shell 的 `/tmp` 下，跨命令不保留；第 10 节给出墙钟、逐种子汇总、曲线和检查结果。它是非正式证据，用于验证逐种子聚合与预注册口径，不能替代宿主 GPU 正式运行，也不用于声称正式性能。
