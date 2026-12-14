# Path B 全局成果总账 · 2026-12-09

任何本地或新接手 Agent 必先读本页。主线采用物理无量纲 Path B：标称任务量 12 Mbit，基站每帧能耗参考 180 J，帧长 5 s，能耗权重 β_E=1，默认工作点 V=0.3。五个种子为 42、123、456、789、1000。方法差异的 95% Student t 区间按种子配对计算，单方法区间按种子计算。表内仅显示四舍五入后的数值。正式报告与汇总 CSV 随 Git 同步，逐帧原始记录、清单、权重与图表留在服务器归档。已有报告中的部分归档链接需在服务器打开。

## 版本与证据入口

| 提交 | 用途 | 正式报告 |
| --- | --- | --- |
| `64aaa3b` | M1 Step 1，物理尺度与 V 扫描 | [报告](../results/v2_physical_scaling_20261205/step1_v_pareto_sweep_5seed/report.md) |
| `deffad4` | M1 Step 2，统一双臂基准及 V 消融 | [报告](../results/v2_physical_scaling_20261205/step2_unified_and_pareto_5seed/report.md) |
| `140ba9a` | M2，算法升级及公平消融 | [报告](../results/v2_physical_scaling_20261205/milestone2_algo_upgrade_5seed/report.md) |
| `2d7d015` | M3，非对称、潮汐与 RF 泛化 | [报告](../results/v2_physical_scaling_20261205/milestone3_realistic_5seed/report.md) |
| `4fec24d` | 导师三项最小补实验 | [报告](../results/v2_physical_scaling_20261205/advisor_followup_minimal_5seed/report.md) |
| `11b20cf` | 历史文档归档及同步前封板基线 | [文档导航](README.md) |
| `e8fede7` | 从 `11b20cf` 切出的独立工程分支 `codex/cpp-accel-prototype` | [对拍与测速](https://github.com/SuyingHuang/Undergraduate-Thesis-Research-Record/blob/e8fede70226cce8454fc9c6bb5f15a122c5a57ef/results/cpp_accel_prototype/report.md) · [编译与启用](https://github.com/SuyingHuang/Undergraduate-Thesis-Research-Record/blob/e8fede70226cce8454fc9c6bb5f15a122c5a57ef/cpp_ext/README.md) |

## 常规对称 3×10 主表

同一 V=0.3、legacy `full512=[0,512)` 协议，五种子均值。Jain 每种子用窗口内三站累计上星任务数计算，再取种子均值，COB 的三站计数均为零，Jain 未定义。三列物理指标和常规 Jain 保留三位小数，补实验两行 Jain 保留四位以区分结果。

| 方法 | 变体 | 加权完成时延惩罚 (s/任务) | 总积压 (Mbit) | BS 能耗 (J/站/帧) | 上星 Jain |
| --- | --- | ---: | ---: | ---: | ---: |
| `LDA_G1` | 线性宽搜 | 4.624 | 80.066 | 176.643 | 0.967 |
| `COB` | 全 BS 基线 | 4.784 | 72.948 | 177.587 | 未定义 |
| `MTD` | 每站固定 2 个 LEO 名额 | 3.830 | 46.802 | 138.377 | 1.000 |
| `Heuristic_satdelay_topk_b8` | 卫星传输时延启发式 | 4.134 | 57.895 | 157.159 | 1.000 |
| `C_trueDPP_b16` | 精确二次坐标爬山 | 3.608 | 36.544 | 122.051 | 0.603 |
| `Arch1_ResMLP_topk_b16` | 架构 1，冻结 Top-k | 3.701 | 38.858 | 135.346 | 0.985 |
| `Arch2_LocalEquiv_topk_b16` | 架构 2，冻结 Top-k | 3.325 | 23.163 | 116.941 | 0.999 |
| `LocalEquiv_hybrid_b16` | 架构 2，融合搜索冻结 | 3.304 | 25.865 | 97.721 | 0.9995 |
| `LocalEquiv_hybrid_b16_onlineSD` | 架构 2，融合搜索 + onlineSD | 2.967 | 14.007 | 75.210 | 0.9994 |
| `A_equiv_pooled_topk_b16` | 架构 3，DeepSets 冻结 Top-k | 3.648 | 33.756 | 146.439 | 0.994 |
| `Arch4_HierAttn_topk_b16` | 架构 4，冻结 Top-k | 3.740 | 36.157 | 149.593 | 0.998 |
| `Arch4_HierAttn_hybrid_b16` | 架构 4，融合搜索冻结 | 3.417 | 25.737 | 113.844 | 0.999 |
| `Arch4_HierAttn_hybrid_b16_onlineSD` | 架构 4，融合搜索 + onlineSD | 2.945 | 11.223 | 79.634 | 1.000 |
| `LDA_trueDPP` | 精确二次宽搜 | 2.992 | 13.669 | 80.348 | 0.990 |

M2 旗舰与 LDA 精确二次宽搜在全程的时延/积压/能耗配对差为 −0.047 s、−2.445 Mbit、−0.714 J，三项区间均跨零。后半程差为 −0.222 s、−8.439 Mbit、−12.693 J，每项 5/5 更低且区间仍跨零。上星计数与配对数据见 [M2 汇总](../results/v2_physical_scaling_20261205/milestone2_algo_upgrade_5seed/unified_ablation_summary.csv)、[M2 配对](../results/v2_physical_scaling_20261205/milestone2_algo_upgrade_5seed/unified_pair_differences.csv) 与 [导师 3A 汇总](../results/v2_physical_scaling_20261205/advisor_followup_minimal_5seed/exp3a_architecture_summary.csv)。补实验两行 Jain 分别从其封存清单绑定的 5 个 `raw/3A/seed*/LocalEquiv_hybrid_b16*.json` 复算，未舍入值为 0.9994542051731228 和 0.9993901810450463。

## 历史 2×3 固定快照复算

旧无线、经验尺度、同一历史下层频率分配上复评精确零截断二次漂移。每类 80 个共同快照，每帧比较 64 个掩码，共 15,360 个动作。损失为「线性首选的精确分 − 全枚举最小精确分」，包含零值。最佳动作在 1e−9 容差内无并列。Spearman 为各快照内 64 候选的排名相关系数，再跨快照平均。

| 负载 | 首选翻转 | 损失中位数 | P95 | 最大值 | 平均 Spearman |
| --- | ---: | ---: | ---: | ---: | ---: |
| 默认 | 65/80 | 0.0651 | 0.2263 | 0.3118 | 0.6074 |
| 高负载 | 80/80 | 0.1922 | 0.3098 | 0.3779 | 0.5219 |
| 负载突变 | 70/80 | 0.1223 | 0.3218 | 1.2580 | 0.5276 |
| 全体 | 215/240 | 0.1347 | 0.2968 | 1.2580 | 0.5523 |

各项为线性首选减精确首选的同快照分差。掩码按站点顺序展开，0 表示 LEO，1 表示 BS。

| 快照及掩码（线性 / 精确） | 线性分差 | 队列二次差 | 能耗欠账二次差 | 两类截断差 | 精确分差 | 单独足以翻转的项 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| seed303/step/10 · `111000` / `000010` | −0.104638 | −0.117163 | +1.479848 | 0 | +1.258046 | 能耗欠账二次项 |
| seed505/step/8 · `010010` / `001001` | −0.193499 | +0.600144 | −0.023561 | 0 | +0.383084 | 队列二次项，其中决策前 Q=0 的坐标贡献 +0.542884 |

能耗虚拟队列的零截断会改变边际能价。这两个可追溯实例的截断差均为零，支持的是队列或能耗欠账的二次效应。快照损失衡量一步排序，闭环时延与积压由独立实验给出。归档位于服务器 `results/solver_objective_diagnostics_20261202/static/`，基线 `2da8a20`，`oracle_table.jsonl` SHA-256 为 `0968ecf3f610159f4562dddab40472fd470cf7140bedf5e8f82ba6f2c4c41729`。原第七次核查复算入口为服务器 `/tmp/lda-review7.L4Wt35qt/{replay_static.py,static_stats.py,static_stats.log}`，配合原始 `batches.jsonl`、`states.jsonl`。已发布的 [static 汇总](../results/solver_objective_diagnostics_20261202/static/summary.csv) 记录原闭集线性搜索结果。

### 单翻局部极小与跨站一换一

从历史记录的 8,365 个可达起点重放严格改善单翻（含每快照一个全 BS 起点，共 240 个），固定行优先次序，接受容差 1e−12，并确认终点所有合法单翻均无改善。按快照和终点掩码去重得到 930 个终点，其中 891 个有合法交换，563 个存在改善交换，覆盖 **135/240** 个快照（默认/高负载/突变为 17/74/44）。有改善终点的最佳交换收益中位数/P95/最大值为 **0.044307 / 0.135190 / 0.213620**。反向扫描得到 136/240，快照比例依赖扫描顺序。

`seed505/step/8`，母动作 `110000`。BS1-U2 任务 17.223 Mbit 从 LEO 退回本站，BS0-U1 任务 27.146 Mbit 从本站转入 LEO。两项作为同一完整候选重评。下表采用 [BJAS 表 II](https://arxiv.org/html/2611.19225v2#S2.T2) 的四方案结构，评价量为本项目的精确无量纲分。

| 方案 | 掩码 | 历史线性分 | 精确分 | 相对母动作精确分变化 |
| --- | --- | ---: | ---: | ---: |
| 母动作 | `110000` | 4.5773778102 | 5.4529571179 | 0 |
| 只退 BS1-U2 | `110001` | 4.6647093187 | 5.5062890230 | +0.0533319051 |
| 只进 BS0-U1 | `100000` | 4.5881780632 | 5.4729703060 | +0.0200131881 |
| 同时一换一 | `100001` | 4.6660284593 | 5.2393373262 | −0.2136197917 |

`seed101/step/8` 给出与单翻扫描次序无关的反例。从历史实际访问起点 `000100`，枚举所有严格下降的单翻路径（含可先翻第三人），只有 5 个可达掩码（含起点），最低精确分 −3.0092663268。行序到达 `100100`（−2.9767996300）后，交换 BS0-U2 回本站与 BS1-U0 上星到 `101000`（−3.1543866998），优于该起点的全部严格下降单翻路径。四案与可达掩码记录在服务器 `/tmp/lda-review7.L4Wt35qt/static_swaps_examples.json` 和 `static_stats.log`。

## M3 多场景泛化

S1/S2 每条 512 帧，9 方法 × 5 种子。S3 每条 128 帧，新跑 25 块并合并只读冻结对照，RF 主窗口为 `[34,108)`（74 帧）。见 [M3 正式报告](../results/v2_physical_scaling_20261205/milestone3_realistic_5seed/report.md)。

- **S1 静态非对称热点**。HierAttn 融合搜索 + onlineSD 相对自身冻结版，时延/积压分别降 0.249 s/13.575 Mbit，均 5/5。相对同样使用融合搜索和 onlineSD 的 LocalEquiv，时延/积压/能耗分别降 0.276 s/14.982 Mbit/4.885 J，均 5/5，配对区间均排除零。相对 `C_trueDPP_b16`，时延和积压分别高 0.179 s 和 7.269 Mbit，均 5/5 较差。[S1 汇总](../results/v2_physical_scaling_20261205/milestone3_realistic_5seed/s1_asymmetric_summary.csv) · [S1 配对](../results/v2_physical_scaling_20261205/milestone3_realistic_5seed/s1_pair_differences.csv)
- **S2 潮汐迁移**。四段热点为 BS0 → BS1 → BS2 → BS0+BS1，各 128 帧。全程 HierAttn onlineSD 对相同搜索和自蒸馏的 LocalEquiv，时延/积压/能耗差依次为 −0.263 [−0.392, −0.134] s、−16.054 [−21.755, −10.352] Mbit、−2.678 [−4.336, −1.020] J，三项均 5/5。Phase C 热点迁至 BS2 时，`C_trueDPP_b16` 的三站上星份额为 93.302% / 4.985% / 1.713%。固定从 BS0 开始枚举的实现形成索引次序偏置。640 个逐帧搜索账本中，9,600 次单翻评估分到 BS0/BS1/BS2 的次数为 6,333/3,217/50，BS2 仅在 38/640 帧进入评估。C 在该相段仍有最低全网时延和积压点估计。量化重排索引后的收益仍需站号置换。HierAttn 和 LocalEquiv onlineSD 的 Phase C 热点份额分别为 46.436% 和 27.482%。[S2 汇总](../results/v2_physical_scaling_20261205/milestone3_realistic_5seed/s2_tidal_summary.csv) · [分相数据](../results/v2_physical_scaling_20261205/milestone3_realistic_5seed/s2_tidal_phases.csv)
- **S3 真实星历 RF**。M2 RF 全程冻结，M3 的 fastSD 对照从第 34 帧开始累积 16 帧有效标签，第 49 帧决策后首次更新，第 50 帧最早可能改变决策。首次实际路由变化在第 50–56 帧，形成 16 帧采样预热及其后 0–6 帧的决策滞后。最终第 105 帧更新，每方法种子共 15 步。ResMLP、LocalEquiv、HierAttn 的过境窗时延配对差分别为 −0.126 [−0.467, 0.214]、+0.403 [−0.131, 0.937]、+0.036 [−0.196, 0.267] s/任务。三个区间均跨零。[RF 分方法及逐种子时间](../results/v2_physical_scaling_20261205/milestone3_realistic_5seed/s3_rf_fastsd_summary.csv)

## 导师补实验

**Exp 1 · 同起点、同评分、实评满 b=16。** 以均匀样本为主，每场景 320 帧。纯交换无合法邻居会提前停机，因此等预算比较只用三臂都实评 16 个唯一动作的帧。负值利于有交换臂。

| 场景 | 等预算帧数 | 混合 − 纯单翻，均值 [95% CI] | 帧胜/平/负 | 纯交换 − 纯单翻，均值 [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| 对称 legacy | 311/320 | −0.002907 [−0.006599, 0.000786] | 59/182/70 | +0.007674 [0.003810, 0.011537] |
| S1 | 286/320 | −0.015063 [−0.017676, −0.012451] | 134/124/28 | −0.025966 [−0.037421, −0.014511] |
| S2 | 282/320 | −0.014213 [−0.017660, −0.010767] | 120/129/33 | −0.017285 [−0.025781, −0.008789] |

三个场景的 3×10 纯单翻无改善帧分别为 105、125、151，**查尽单翻邻域的终点均为 0**。本表支持热点场景的等预算一步评分收益。历史交换胜出子集用于检验机制，不能代表发生率。2×3 的局部极小证明另见前节。[交换汇总](../results/v2_physical_scaling_20261205/advisor_followup_minimal_5seed/exp1_swap_summary.csv) · [同分动作数](../results/v2_physical_scaling_20261205/advisor_followup_minimal_5seed/exp1_swap_targets.csv)

**Exp 2A · 固定掩码重分频。** 每类 25 帧，物理约束与旧任务满频保持不变，生产 KKT 和三起点 SLSQP 都用精确二次漂移评价。表中找到的可行改善是生产 KKT 次优性差距的**下界**。松弛上界来自放松共享容量和 BS 新任务能耗。重新分配频率后离散最优卸载动作是否换位仍为开放问题。

| 状态 | 可行改善中位 / P95 / 最大 | 松弛上界中位 / 最大 |
| --- | ---: | ---: |
| BS 空队列 | 0.047136 / 0.363575 / 0.407788 | 0.454962 / 0.822268 |
| 欠账近截断 | 0.084843 / 0.197862 / 0.780165 | 0.571439 / 1.682880 |
| 热点或能耗绑定 | 0.088084 / 0.502092 / 0.575957 | 1.392530 / 1.852830 |

[下层统计与约束核验](../results/v2_physical_scaling_20261205/advisor_followup_minimal_5seed/exp2a_lower_summary.csv)

**Exp 2B · 评分 × 旧任务清算。** 同版 Path B V=0.3、同原生 LDA 宽搜、同下层 KKT，5 种子 × 256 帧。75% 是旧任务能耗预算上限。每格依次为时延惩罚、积压、BS 平均能耗。

| 上层评分 | 满频清算 `legacy` | 能耗感知清算 `continuation_budgeted` |
| --- | ---: | ---: |
| linear | 4.598 s / 78.774 Mbit / 175.176 J | 2.927 s / 26.061 Mbit / 122.245 J |
| true_dpp | 2.967 s / 12.655 Mbit / 78.428 J | 2.628 s / 2.139 Mbit / 54.434 J |

同列精确评分相比线性评分三项均为 5/5 改善。以满频清算的精确评分收益作分母，75% 清算全程保留三项收益的 18.3% / 36.2% / 70.1%，后半程为 17.9% / 35.8% / 69.6%。全程收益差的配对区间在时延、积压上排除零，在 BS 能耗上跨零。[四格均值](../results/v2_physical_scaling_20261205/advisor_followup_minimal_5seed/exp2b_clearing_summary.csv) · [配对](../results/v2_physical_scaling_20261205/advisor_followup_minimal_5seed/exp2b_clearing_pairs.csv) · [收益保留](../results/v2_physical_scaling_20261205/advisor_followup_minimal_5seed/exp2b_clearing_retention.csv)

**Exp 3A · 对称架构补齐。** LocalEquiv onlineSD 减冻结版，时延/积压/能耗变化为 −0.337 [−0.572, −0.102] s、−11.858 [−19.165, −4.551] Mbit、−22.511 [−38.385, −6.638] J（全程均 5/5）。对称场景 HierAttn onlineSD 减 LocalEquiv onlineSD 三项区间均跨零，能耗点估计高 4.424 J。S1/S2 的优势对应场景变化。[架构配对](../results/v2_physical_scaling_20261205/advisor_followup_minimal_5seed/exp3a_architecture_pairs.csv) · [逐种子差值](../results/v2_physical_scaling_20261205/advisor_followup_minimal_5seed/exp3a_architecture_seed_pairs.csv)

**Exp 3B · 固定人数的排名反事实。** 固定每帧 `anchor_k`，只替换 Phase A 的神经排序与卫星传输时延排序。预算、评分及 Phase B 的神经不确定度和压力规则一致。下表为神经减传输时延排序的精确分均值 [95% CI]，括号后为帧胜/平/负。

| 架构权重 | legacy | S1 |
| --- | --- | --- |
| HierAttn 冻结 | −0.033873 [−0.040955, −0.026790] · 212/47/61 | −0.013344 [−0.034146, 0.007457] · 79/182/59 |
| HierAttn 在线 | −0.040383 [−0.046732, −0.034034] · 236/49/35 | −0.087388 [−0.113064, −0.061712] · 253/30/37 |
| LocalEquiv 冻结 | −0.019597 [−0.029388, −0.009805] · 191/49/80 | 0 [0, 0] · 0/320/0 |
| LocalEquiv 在线 | −0.023722 [−0.036463, −0.010981] · 190/77/53 | −0.025803 [−0.053518, 0.001912] · 112/180/28 |

S1 冻结 LocalEquiv 的锚点范围 12–22，中位数 17。两种排名都在 **320/320** 帧选中零上星前缀作为 Phase A 胜者，再用相同 Phase B 得到相同动作。该坍缩限制了排名对照的辨识力。S1 HierAttn 的锚点中位数从冻结的 9 降至在线的 4，两种排名均选零上星前缀的帧数由 182/320 降至 28/320。锚点变化是观察到的伴随变化，固定人数消融本身隔离 Phase A 排序。锚点及候选的复核来自服务器封存的 `raw/replay/S1/seed*.json`。[排名汇总](../results/v2_physical_scaling_20261205/advisor_followup_minimal_5seed/exp3b_ranking_summary.csv)

## 单核时延与 C++17 原型

同步 CUDA，seed 42。旗舰窗为 `[64,96)`，每组 32 帧。毫秒为纯决策均值，端到端另计环境和训练。宽搜基准 640.52 ms 来自 Step 2 对称场景 `[0,32)`。

| 场景 | 归档 Python | 本次同核 Python | C++ | 对本次 Python | 对归档宽搜 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M2 对称 | 131.54 | 133.55 | 7.52 | 17.75× | 85.15× |
| M3 S1 | 148.92 | 149.65 | 7.55 | 19.82× | 84.85× |

原型固定状态对拍 256 帧，频率与评分误差 0.0，候选路径和缓存账本一致。两条 512 帧闭环共 1,024 帧的完整动作、状态、权重哈希逐帧一致，三个主指标差为 0.0。两场景各 32/32 帧纯决策 ≤20 ms，含训练的端到端各 28/32 帧 ≤20 ms，两场景的 C++ 纯决策和端到端 ≤150 ms 达标率均为 100%。正式主线默认 Python，C++ 位于独立分支并需显式启用。[Step 2 宽搜](../results/v2_physical_scaling_20261205/step2_unified_and_pareto_5seed/latency_serial_profile.csv) · [M2](../results/v2_physical_scaling_20261205/milestone2_algo_upgrade_5seed/latency_serial_profile.csv) · [M3 S1](../results/v2_physical_scaling_20261205/milestone3_realistic_5seed/s1_serial_latency.csv) · [C++ 原型汇总](https://github.com/SuyingHuang/Undergraduate-Thesis-Research-Record/blob/e8fede70226cce8454fc9c6bb5f15a122c5a57ef/results/cpp_accel_prototype/profile_summary.csv)

## 七条强制口径红线

1. **理论与排序。** 经典 DPP 的长期稳定性保证依赖理论前提，有限时域的单帧排序保真度需单独验证。生产下层为线性目标构造的耦合 KKT 候选解，上层精确评分使用实际单步状态的零截断二次漂移。静态全枚举复评和固定掩码重分频分别回答两个问题。
2. **旗舰与宽搜。** 表述为「统计持平、后半程稳态 5/5 略优」。此处统计持平指三个配对区间跨零，后半程是观察窗口；5/5 是逐种子方向，正式等效性检验尚无。预算写 16 候选对历史约 96 候选宽搜。
3. **降幅和版本。** 统一按 `(线性五种子均值 − 精确五种子均值) / 线性五种子均值`，指标次序为时延惩罚、积压、BS 平均能耗。主线 Path B V=0.3 常规全程为 **35.3% / 82.9% / 54.5%**，RF 过境窗为 **32.2% / 78.5% / 49.3%**。v1 的 **35.5% / 87.7% / 58.9%** 和 RF **30.5% / 82.7% / 53.4%** 来自经验口径历史统一基准的回溯复算（服务器 `/tmp/lda-review7.L4Wt35qt/archive_science.log`）。[Path B Step 2 真值表](../results/v2_physical_scaling_20261205/step2_unified_and_pareto_5seed/unified_summary.csv)
4. **单位和预算。** `PAoI/Cost` 统一写「加权完成时延惩罚（s/任务）」。基站能耗写 J/站/帧。75% 指旧任务能耗预算上限。Jain 指明按上星计数或站点时延计算。[指标定义](METRIC_DEFINITION.md)
5. **V 的可行性。** V=100 的 G1/trueDPP 全程均值接近且均超 180 J 预算线，分别为 201.520/201.491 J，时延 2.825/2.834 s，积压 17.016/17.178 Mbit。V=3 的 trueDPP 后半程为 179.717 J，区间 [178.129, 181.306]，按单种子的跨站均值为 4/5 达线。结论仅限该有限窗五种子跨站均值。V=0.3 是依据同一有限窗跨站预算筛选与帕累托规则选定。[V 扫描汇总](../results/v2_physical_scaling_20261205/step1_v_pareto_sweep_5seed/summary.csv)
6. **743,040 帧零违约。** 指历史审计覆盖的 573,440（v1 正式参数扫）、30,720（v1 Exp4）、89,600（Step 1）、49,280（M3）条轨迹帧记录，核验 BS 算力、LEO 算力与 LEO 每帧能耗硬约束。跨方法帧记录可以共享外生输入。BS 180 J 是长期平均软约束，历史核查计到 459,147 个站帧超过 180 J。部分 v1 原目录已归档清理，审计口径及拆分保留在服务器 `/tmp/lda-review7.L4Wt35qt/archive_constraints.log`。[Step 1 硬门禁](../results/v2_physical_scaling_20261205/step1_v_pareto_sweep_5seed/report.md) · [M3 硬门禁](../results/v2_physical_scaling_20261205/milestone3_realistic_5seed/report.md)
7. **架构归因与缓存。** HierAttn 对 LocalEquiv 写「跨站注意力 + 独立人数头的整体分层架构优势」，并注明支持该结论的 S1/S2 配对场景。71.2% 是 M2 BS 求解总复用率，对 1,579,416 次请求，跨批命中 226,085 次（14.3%），批内合并 898,016 次（56.9%）。[M2 原报告](../results/v2_physical_scaling_20261205/milestone2_algo_upgrade_5seed/report.md)

历史求解器同目标加速另见 [BS 优化器报告](../results/solver_objective_diagnostics_20261202/bs_optimizer_speedup/report.md)、[静态 anytime 汇总](../results/solver_objective_diagnostics_20261202/static/anytime_summary.csv) 和 [静态计时汇总](../results/solver_objective_diagnostics_20261202/static/timing_summary.csv)。

## 节 A · P0 物理与统计修复补录

原表保留历史实验口径。本节的 P0 数值来自与 M3 匹配的五种子补实验，种子为 42、123、456、789、1000。时延罚值为 s/任务，积压为帧末全网 Mbit，BS 能耗为 J/站/帧。配对区间采用双侧 95% Student-t，自由度为 4。[P0 审计报告](../results/v2_physical_scaling_20261205/p0_audit_fixes_5seed/report.md)

### P0-1 · S3 单星共享

`single_sat_shared` 将每帧新旧任务共同计入单星处理量与能耗。S3 同时启用统一完成判据。各方法的 370 个过境帧中，超过 100 Mbit 的帧数为 G1 107→0、LDA_trueDPP 2→0、冻结 HierAttn 17→0、fastSD 25→0，MTD 与 C 均为 0→0。修复后物理硬违约为零，单星处理量峰值为 96.125 Mbit（约 96.1 Mbit），能耗峰值为 80.000 J。[S3 物理复算](../results/v2_physical_scaling_20261205/p0_audit_fixes_5seed/p0_1_rf_physical.csv)

| 方法（S3 过境窗 [34,108)） | 时延罚值 | 积压 | BS 能耗 |
| --- | ---: | ---: | ---: |
| LDA_trueDPP | 3.028 | 13.36 | 79.04 |
| HierAttn_hybrid_b16_fastSD | 3.658 | 32.30 | 127.54 |
| C_trueDPP_b16 | 3.712 | 39.19 | 128.45 |
| MTD | 3.828 | 46.32 | 136.10 |
| HierAttn_hybrid_b16（冻结） | 3.860 | 38.50 | 142.17 |
| LDA_G1 | 4.534 | 73.55 | 171.14 |

在修复后的 S3 过境窗，LDA_trueDPP 相对 LDA_G1 的罚值、积压、能耗降幅依次为 **33.2% / 81.8% / 53.8%**。这对原生配置同时切换了线性／精确评分与顺序／交错搜索；S1/S2 的独立评分效应见 P0-3。fastSD 减冻结 HierAttn 的过境罚值差为 −0.201 [−0.795, +0.393] s/任务，区间跨零。[P0 报告及区间](../results/v2_physical_scaling_20261205/p0_audit_fixes_5seed/report.md)

### P0-2 · 统一完成判据

S1/S2 采用 `1e-6 bit` 完成容差，统一归零 67,290 个新任务的微小正残量，最大原始残量为 8.83×10⁻⁷ bit，旧 BS 与旧卫星均为零次。完成率按统一容差和跨帧事件计算。已完成 P95 使用精确完成时刻，含右删失 P95 用窗口结束时的已等待时长表示未完成任务的观察下界。二者分别报告。[事件合计](../results/v2_physical_scaling_20261205/p0_audit_fixes_5seed/p0_2_event_totals.csv) · [容差检查](../results/v2_physical_scaling_20261205/p0_audit_fixes_5seed/p0_2_completion_sensitivity.csv)

| S1 全程方法 | 时延罚值 | 积压 | BS 能耗 | 当帧完成 | 窗口总完成 | 已完成 P95 / 含删失下界 P95（s） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HierAttn_hybrid_b16_onlineSD | 4.382 | 70.92 | 128.31 | 73.641% | 99.965% | 7.364 / 7.364 |
| LDA_G1 | 4.362 | 81.79 | 130.92 | 74.350% | 99.954% | 6.691 / 6.691 |

onlineSD 减 LDA_G1 的罚值差为 +0.020 [−0.057, +0.097] s/任务，区间跨零。onlineSD 的积压和 BS 能耗均值更低。[S1/S2 指标与口径](../results/v2_physical_scaling_20261205/p0_audit_fixes_5seed/report.md)

### P0-3 · 原生 LDA 等预算完全交叉

以下各格依次列五种子全程均值（时延罚值 / 积压 / BS 能耗）。在两个场景，精确评分配顺序搜索的罚值和积压均值最低。

| 场景 | 评分 | 顺序搜索 | 交错搜索 |
| --- | --- | ---: | ---: |
| S1 | linear | 4.362 / 81.79 / 130.92 | 4.350 / 77.02 / 130.64 |
| S1 | true_dpp | 4.205 / 65.39 / 129.87 | 4.263 / 67.94 / 128.57 |
| S2 | linear | 4.499 / 81.43 / 135.41 | 4.454 / 77.81 / 136.74 |
| S2 | true_dpp | 4.375 / 70.69 / 130.72 | 4.419 / 72.37 / 134.97 |

评分主效应在 S1/S2 分别降低罚值 0.122/0.079 s/任务、积压 12.742/8.090 Mbit，四个区间均排除零。搜索顺序在两项指标上的主效应区间均跨零，交互方向表明交错搜索削弱了这两个场景的评分收益。[四格汇总](../results/v2_physical_scaling_20261205/p0_audit_fixes_5seed/p0_3_factorial_2x2_summary.csv) · [配对效应](../results/v2_physical_scaling_20261205/p0_audit_fixes_5seed/p0_3_paired_effects.csv)

**预算口径。** M1/M2 的原生 LDA 历史宽搜使用动态 $\delta_t$，未设置独立的候选数硬上限。M1 常规场景 $V=0.3$ 下，G1 与 trueDPP 实评均值分别为 96.31 和 98.71，峰值均为 135。S3 的原生 LDA 沿用宽搜，P0 修复版全程均值为 74.66/75.08，过境窗为 127.73/128.42，峰值均为 135。M3/P0 的 S1/S2 比较使用 $b\leq16$ 截断版；P0-3 的四格保持相同上限。引用时注明范围和版本。[M1 报告](../results/v2_physical_scaling_20261205/step2_unified_and_pareto_5seed/report.md) · [M2 报告](../results/v2_physical_scaling_20261205/milestone2_algo_upgrade_5seed/report.md) · [P0 报告](../results/v2_physical_scaling_20261205/p0_audit_fixes_5seed/report.md)

## 节 B · Phase 1–3D 扩展机制探索结论

**收官决定为保留现有默认旗舰，停止继续扩展 Phase 3E。** 扩展实现、测试和各阶段的顶层报告、独立审核记录归档至 `codex/phase1-3d-exploration`。[探索归档分支](https://github.com/SuyingHuang/Undergraduate-Thesis-Research-Record/tree/codex/phase1-3d-exploration)

1. **需求门控（Phase 2）。** 至少观测四帧后，以最近八帧跨站卸载需求均值判定。最大站需求为正且至少为最小站的 1.5 倍时，才启用跨站负载候选。`Gated_DropDuplicate` 相对 Baseline 在 S1/S2 的罚值差为 −0.208/−0.154 s/任务，均 5/5 同向；−0.210/−0.144 属于 `Gated_AdaptiveBudget`。对称 legacy 的门控全程关闭，Always_Restore 的 +0.460 s/任务变为 Gated_DropDuplicate 的 −0.011 [−0.098, +0.075]。Phase 3A 的新负载实验显示，固定门控在动态场景的优势随负载变化。[Phase 2 报告](https://github.com/SuyingHuang/Undergraduate-Thesis-Research-Record/blob/codex/phase1-3d-exploration/results/v2_physical_scaling_20261205/phase2_adaptive_candidate_5seed/report.md) · [Phase 3A 报告](https://github.com/SuyingHuang/Undergraduate-Thesis-Research-Record/blob/codex/phase1-3d-exploration/results/v2_physical_scaling_20261205/phase3a_load_generalization/report.md)
2. **分站名额的结构价值（Phase 3B）。** 固定 KQ 人数来源，Station_QSum 相对 Global_QSum 的动态全程罚值差为 −0.072 s/任务，5/5 模型组和 10/10 环境同向，P1 的 Holm p=0.004677。该配对的积压差为 −2.99 Mbit；对 K0 和 KQ 等权后的分站主效应为 −3.22 Mbit。[Phase 3B 报告](https://github.com/SuyingHuang/Undergraduate-Thesis-Research-Record/blob/codex/phase1-3d-exploration/results/v2_physical_scaling_20261205/phase3b_station_quota_5seed/report.md)
3. **表示漂移与教师偏置（Phase 3C）。** 在线更新主干使冻结的离线名额头输入发生漂移。在共同教师状态上，Live + Fixed 的期末 KQ MAE 为 3.203，固定特征保持初始约 0.766。旧 C 教师在 3C 的 BS2 平均上星人数为 0.0063，仅 0.56% 的帧有非零名额，按总人数计算约为 0.14% 份额；0.07% 为 3B 报告的份额。五项主检验经 Holm 校正均未显著，因此收官版本不纳入名额同步蒸馏。[Phase 3C 报告](https://github.com/SuyingHuang/Undergraduate-Thesis-Research-Record/blob/codex/phase1-3d-exploration/results/v2_physical_scaling_20261205/phase3c_online_quota_5seed/report.md)
4. **教师站序与条件穷举（Phase 3D）。** A0 稳定期，C0 对三站的搜索机会覆盖率为 100%/50%/0%，C3/C4 均为 50%/50%/50%。在动态稳定期，C3 相对 C0 的最差站罚值从 4.825 降至 4.552 s/任务，全网平均罚值升高 0.149 s/任务（10/10 环境，Holm p=1.70×10⁻⁶）。C3/C4 的平均罚值为 4.234/4.227 s/任务，积压约 57.2 Mbit，已完成任务 P99 为 9.12–9.40 s。Station_K0 为 4.193 s/任务、50.37 Mbit、P99 7.85 s，Station_K4 为 4.188 s/任务、50.19 Mbit。两种神经方法的端到端计时均值约 172 ms，C3/C4 为 346/336 ms。Station_K4 相对 C3 的动态稳定期罚值配对区间跨零，相对 Pressure_K4（4.211 s/任务）也未通过 Holm 校正。固定名额条件穷举共核验 259,925 个组合。独立的 512,000 对等量抽样显示，相同试探次数下跨站交换潜在改善 0.05140，是站内 0.01838 的 **2.80 倍**，单位为即时 True DPP 目标值。[Phase 3D 报告](https://github.com/SuyingHuang/Undergraduate-Thesis-Research-Record/blob/codex/phase1-3d-exploration/results/v2_physical_scaling_20261205/phase3d_teacher_ranking_5seed/report.md)

## 节 C · 跨站单变量消融补录（`codex/ablation-cross-site-attn`，`21697a9`）

**独立人数头显著降低闭环时延惩罚，跨站自注意力相对池化未证实改善。** [实验报告](https://github.com/SuyingHuang/Undergraduate-Thesis-Research-Record/blob/codex/ablation-cross-site-attn/results/v2_physical_scaling_20261205/ablation_cross_site_attn_5seed/report.md) · [Holm 检验与逐种子差值](https://github.com/SuyingHuang/Undergraduate-Thesis-Research-Record/blob/codex/ablation-cross-site-attn/results/v2_physical_scaling_20261205/ablation_cross_site_attn_5seed/primary_holm_comparisons.csv)

五臂统一采用 P0 完成判据（`unified`，容差 `1e-6 bit`）、`V=0.3`、16 候选融合搜索，每场景 5 种子 × 512 帧。四个神经臂使用 `onlineSD`，`PressureRule_K4` 固定人数锚点为 4、零更新。全程 0 物理硬违约、0 兜底，58 项新增单测全部通过。`CrossPool_K` 和 `HierAttn` 参数量分别为 70,594 和 70,722。

**S1+S2 等权主检验。** 每个种子先对两场景的 `full512` 加权时延惩罚等权平均，再取左减右，负值有利于左侧。5 种子配对双侧 Student-t 检验，四项一起做 Holm 校正（α=0.05）。胜/平/负按左侧方法统计。

| 检验 | 对比与机制 | 差值（s/任务） | 95% CI | 胜/平/负 | Holm p | 结论 |
|---|---|---:|---|---:|---:|---|
| P1 | `LocalEquiv_K − LocalEquiv`，新增独立人数头 | **−0.3366** | [−0.419, −0.254] | 5/0/0 | 0.00138 | 显著改善 |
| P2 | `CrossPool_K − LocalEquiv_K`，跨站池化替换第 2 层站内注意力 | **+0.0774** | [+0.034, +0.120] | 0/0/5 | 0.01509 | 显著退化 |
| P3 | `HierAttn − CrossPool_K`，跨站自注意力相对跨站池化 | **+0.0360** | [−0.022, +0.094] | 1/0/4 | 0.160 | 未证实改善 |
| P4 | `HierAttn − PressureRule_K4`，注意力相对物理压力规则 | **+0.1345** | [+0.093, +0.176] | 0/0/5 | 0.00262 | 压力规则显著占优 |

相对 `HierAttn`，压力规则仅在 S1、S2 占优。在对称 legacy 中，压力规则以 4.316 s/任务显著落后于 `HierAttn` 的 3.020 s/任务（左减右 95% CI [−1.473, −1.121]，该场景单列比较未纳入主检验）。

**三场景 `full512` 五种子均值。** 本表积压取全部 512 个帧末总积压的均值，分支 `report.md` 第 2 节积压列仅取第 511 帧终值（帧号从 0 起）。时延及差值按报告显示值取整，精确值见分支 CSV。

| 场景 | 方法 | 加权时延惩罚（s/任务） | 512 帧均积压（Mbit） | BS 能耗（J/站/帧） |
|---|---|---:|---:|---:|
| legacy | `LocalEquiv_K` | 2.803 | 6.87 | 69.11 |
| legacy | `CrossPool_K` | 2.963 | 11.73 | 81.00 |
| legacy | `LocalEquiv` | 3.007 | 15.17 | 78.03 |
| legacy | `HierAttn` | 3.020 | 13.38 | 85.32 |
| legacy | `PressureRule_K4` | 4.316 | 63.80 | 171.19 |
| S1 | `PressureRule_K4` | 4.209 | 70.55 | 129.90 |
| S1 | `LocalEquiv_K` | 4.256 | 65.67 | 130.15 |
| S1 | `CrossPool_K` | 4.323 | 68.33 | 128.71 |
| S1 | `HierAttn` | 4.382 | 70.92 | 128.31 |
| S1 | `LocalEquiv` | 4.627 | 84.36 | 134.18 |
| S2 | `LocalEquiv_K` | 4.338 | 66.64 | 134.25 |
| S2 | `PressureRule_K4` | 4.343 | 75.14 | 134.74 |
| S2 | `CrossPool_K` | 4.426 | 70.23 | 133.60 |
| S2 | `HierAttn` | 4.439 | 69.89 | 133.65 |
| S2 | `LocalEquiv` | 4.641 | 83.82 | 136.35 |

**固定人数同状态反事实。** 640 个决策前状态按 S1/S2 × 双母轨迹（`HierAttn`、`LocalEquiv_K`）× online/frozen × Phase A/final 分为 16 组。**16/16 组**中，`LocalEquiv_K` 的单步精确 True DPP 分数均值均低于 `CrossPool_K`、`HierAttn`、`PressureRule` 和 `SatDelay`。这是组均值比较，不代表逐帧全胜。

**归因边界。** P2 同时替换了第 2 层站内注意力，不能把差异全部归因于新增跨站统计量。`LocalEquiv_K` 的 `count_loss` 梯度在训练期回传共享编码器。前向时扰动 BS1、BS2 输入，BS0 逐用户 logits 的最大绝对变化严格为 `0.0`，未发生跨站泄漏。
