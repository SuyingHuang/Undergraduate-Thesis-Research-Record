# 空天地一体化网络资源调度（LDA）

**最新研究进展与报告入口**

> **任何本地或新接手 Agent 必先阅读此全局成果总账。** [最新成果、数据与引用口径](docs/RESULTS_MASTER_20261209.md)

Path B 物理无量纲归一化的正式提交基准、运行入口和五种子报告集中在此。 [文档导航](docs/README.md) · [M1 Step 1 帕累托摸底](results/v2_physical_scaling_20261205/step1_v_pareto_sweep_5seed/report.md) · [M1 Step 2 统一基准](results/v2_physical_scaling_20261205/step2_unified_and_pareto_5seed/report.md) · [M2 算法升级与公平消融](results/v2_physical_scaling_20261205/milestone2_algo_upgrade_5seed/report.md) · [M3 非对称、潮汐与 RF 泛化](results/v2_physical_scaling_20261205/milestone3_realistic_5seed/report.md)

本仓库提供 LDA、LDA2 消融变体及 COB/MTD 基线的仿真代码。

当前版本完成了工程清理、共享卫星状态扩展、物理记账修正和回归测试。它是后续重新标定与正式实验的代码基线；仓库发布正式报告与核心汇总表，论文正文、逐帧实验归档和答辩材料另行保存。

代码历史上将 `Cost` 和相关变量命名为 `PAoI`，但其实际定义是对跨帧未完成
任务额外加权的完成时延惩罚，并非按接收端时间戳重建的真实峰值 AoI。本文档和
后续论文统一称其为“PAoI 导向的加权完成时延惩罚”（简称“时延惩罚”）。公式、
适用边界和论文推荐表述见
[`docs/METRIC_DEFINITION.md`](docs/METRIC_DEFINITION.md)。该决定只修正解释口径，
不改变现有目标函数和实验代码。

文档导航见 [`docs/README.md`](docs/README.md)，实验设计与结果索引见
[`analysis/README.md`](analysis/README.md)，当前阶段的审计和路线图见
[`PROJECT_REVIEW_AND_ROADMAP.md`](PROJECT_REVIEW_AND_ROADMAP.md)。

## 环境与入口

本次验证环境：Python 3.11.16、PyTorch 2.5.1+cu121、NumPy 2.4.6、SciPy 1.17.1、
Matplotlib 3.11.1（`/home/hp/miniconda3/envs/sagin`）。依赖见 requirements.txt；
测试使用标准库 unittest，无需 pytest。现有 Conda 环境不需要重新配置。
`requirements.txt` 只设下界，因此该环境不是锁定复现，记录数值前应以 manifest 中
的 `runtime` 字段为准。

推荐从统一控制入口开始；它只转发到现有脚本，不改变历史入口的行为：

```bash
scripts/ldactl help
scripts/ldactl test
scripts/ldactl smoke
scripts/ldactl formal status
```

正式实验的冻结口径、启动门槛和恢复方式集中在
[`docs/EXPERIMENT_GUIDE.md`](docs/EXPERIMENT_GUIDE.md)。

```powershell
# 从项目根目录执行
& 'D:/Anaconda/envs/thesis_env/python.exe' -X utf8 -m unittest discover -s tests -p 'test_*.py' -v

# 小规模端到端测试：2 BS × 3 UE、4 算法、2 种子、每次 20 帧
& 'D:/Anaconda/envs/thesis_env/python.exe' -X utf8 run_sweeps.py --smoke

# 选择正式实验（长实验；建议在服务器运行）
& 'D:/Anaconda/envs/thesis_env/python.exe' -X utf8 run_sweeps.py --experiments Exp1_J Exp2_L Exp3_fUE Exp4_K Exp5_UAV Exp6_Bc Exp7_Bsat --frames 4096 --seeds 42 123 456 789 1000 2003 3141 6283 --workers 8
```

其他入口：

- main.py：单次 LDA 仿真及绘图。
- run_experiments.py：单种子四算法比较，仍会覆盖 results/simulation_results_*.pkl。
- run_multi_seed_experiment.py：默认配置的多种子时间轨迹及均值曲线。
- run_sweeps.py：七组参数扫描；建议作为正式实验统一入口。
- analyze_metrics.py：读取指定 logs/sweep 子目录的历史指标，默认展示历史自适应窗口，不等于新主统计视图。
- collect_calibration.py：未训练策略的参考尺度标定；在 env.step 之前采集，结果不会自动覆盖 config.py。

每次仿真都会创建新网络、Adam 和回放池，不自动加载旧模型，属于从头训练。当前没有持久化 checkpoint 或断点续训接口。

### 资源分配修复与诊断消融

默认 `resource_solver='coupled'` 使用与上层评分一致的共享残余任务时延目标，并保留旧求解器的可行解作为比较起点。小节点枚举完成任务集合，大节点使用有限集合近似，不能据此宣称全局最优。`include_baseline_candidates=True` 将 COB/MTD 动作加入候选，只保证同状态的单步目标不更差。

Coupled 路径会在同一帧缓存重复联合动作，批量计算旧求解器 warm start，并用目标下界跳过不可能改善当前解的完成集合；这些优化不删减候选集合。Linux 启动脚本默认把 OMP/MKL/OpenBLAS/NumExpr 内部线程数限制为 1，避免多进程扫描时嵌套线程争用。默认 `J=10、delta_t=0.5` 的隔离 CPU 基准从约 6.0 秒/帧降至约 1.6 秒/帧；实际速度取决于 CPU、候选数和探索窗口。

```bash
python -m unittest discover -s tests
python analysis/check_coupled_oracle.py
python analysis/run_diagnostic_ablation.py --frames 512 --seeds 42 123 --workers 12
# 将下面路径替换为运行时打印的目录
python analysis/summarize_diagnostic.py results/diagnostic/<run-directory>
# 中断后复用完整运行；未完成的单组实验从头运行。参数与源代码必须保持一致。
python analysis/run_diagnostic_ablation.py --frames 512 --seeds 42 123 --workers 12 --resume results/diagnostic/<run-directory>
```

诊断矩阵包括默认点、`L_mean=10 Mb`、`J=8` 三个场景，分别对比旧/新求解器、基线候选、仅上层/仅下层/同时去 PAoI，以及旧 BS 任务的能量感知调度。每组保留源代码快照、参数、工作负载哈希、轨迹和训练更新次数；汇总默认拒绝未完成矩阵，可用 `--allow-partial` 明确导出预览。

统计固定使用后半程；图中黑点代表各个种子。512 帧仅覆盖初步训练（默认至少 256 条经验才开始），不代替长时域、多种子的正式验证。诊断固定原参考尺度，不自动重新标定。当前 `Cost` 是完成时延代理指标，尚未独立重建真实年龄峰值。

### Linux 服务器

`codex/linux-server` 分支对无桌面 Linux 自动启用 Matplotlib `Agg` 后端，并让多进程入口显式使用 `spawn`，避免 PyTorch/科学计算库在 `fork` 后出现线程状态问题。路径均由项目目录动态生成，没有依赖 Windows 盘符。

```bash
# 新克隆；已有仓库首次使用该分支时运行：
# git fetch origin && git switch --track origin/codex/linux-server
git clone --branch codex/linux-server \
  git@github.com:SuyingHuang/Undergraduate-Thesis-Research-Record.git
cd Undergraduate-Thesis-Research-Record

conda create -n thesis_env python=3.11 -y
conda activate thesis_env
python -m pip install -r requirements.txt

# 先验证环境
python -X utf8 -m unittest discover -s tests -p 'test_*.py' -v

# 启动正式实验；脚本无参数时会拒绝启动，避免误跑默认长实验
PYTHON_BIN=python scripts/run_linux.sh \
  --experiments Exp1_J Exp2_L Exp3_fUE Exp4_K Exp5_UAV Exp6_Bc Exp7_Bsat \
  --frames 4096 \
  --seeds 42 123 456 789 1000 2003 3141 6283 \
  --workers 8
```

服务器已启用用户级 systemd linger 时，可用项目自带的短命令在后台运行全部 Exp1–Exp7（当前 service 显式配置为 10 并发）：

```bash
scripts/trainctl start    # 启动，SSH 断开后继续
scripts/trainctl status   # 查看当前实验、worker、任务和帧进度
scripts/trainctl watch    # 每 10 秒刷新详细进度
scripts/trainctl logs     # 跟踪日志，Ctrl+C 不会停止训练
scripts/trainctl stop     # 停止主进程及所有 worker
```

服务器没有桌面时无需安装 X11。可用 `LDA_HEADLESS=0` 强制允许交互绘图，或通过 `MPLBACKEND` 自行选择后端。DNN 推理与训练默认使用 `LDA_DEVICE=auto`：检测到 CUDA 时使用 GPU，否则回退 CPU；也可显式设置为 `cpu`、`cuda` 或 `cuda:N`。多进程参数扫描会把 `auto` 模式的 LDA/LDA2 worker 轮流分配到可见 GPU，实际设备记录在任务日志的 `[DNN] device=...` 行。候选搜索和解析优化仍主要使用 CPU，因此 GPU 迁移不会让整段仿真按纯神经网络训练的比例加速。

启发式基线 COB/MTD 通过 `uses_dnn=False` 显式声明自己不建网络，`set_seed` 因此
只播种 CPU 生成器，不创建 CUDA 上下文。这既符合“启发式算法不初始化 CUDA”，也
限制了故障半径：2026-09-10 曾出现单个 GPU 异常导致同一批次 94/128 任务（含
COB/MTD）全部失败并停摆数小时。sweep 现在会在 manifest 的 `runtime.cuda_health`
记录启动前的 GPU 预检，并用 `--task-retries`（默认 1，可用 `LDA_TASK_RETRIES`
覆盖）重试失败任务，被替换的失败日志保留为 `*.attemptN`。重试面向环境故障，不能
把确定性 bug 当作已修复。

## 模块与算法

执行关系：入口 → 环境生成任务/信道 → Agent 生成候选 → BS/LEO 优化器分配频率 → 候选评分 → 环境记账 → 回放训练。

| 代码标识 | 图例 | 实际含义 |
| --- | --- | --- |
| LDA | LDA1 | 含 PAoI、队列和能耗项的候选评估，监督学习候选优胜动作 |
| AC | LDA2 | 从候选评分和下层 BS/LEO 资源分配中同时去掉 PAoI；没有 Critic |
| COB | COB | 一帧内能本地完成则本地处理，其余任务全部给 BS |
| MTD | MTD | 本地判断后，每个 BS 将卫星传输时间最短的至多 2 个用户给 LEO，其余给 BS |

网络为**每个 BS 一个参数独立的 Actor**（共 `I` 个），彼此不共享权重，Adam 优化器和回放池也各 `I` 份；训练按 BS 完全解耦，每个 Actor 只从自己的回放池采样。每个 Actor 的输入**不是本 BS 的局部状态，而是包含全部 `I` 个基站的完整全局状态**：6 个 `I×J` 块（`L_t`、`Q_bs`、`Q_sat`、`R_BS`、`R_LEOS`，以及可用星上计算时间 `max(0, τ − T_prop − L_t/R_LEOS)`）加 2 个 `I` 维向量（`E_BS`、`T_left`）。因此输入维度为 `6IJ + 2I`；默认 `I=3、J=10` 时是 **186** 维，输出为本 BS 的 `J` 个用户的 BS 卸载概率。该全局向量被复制 `I` 份分别送入各 Actor，所以各 Actor 的差异只来自各自的初始化和各自的监督标签，属于**集中式观测 + 分散式执行**。

当帧旧卫星服务计划与旧卫星能耗**已移出输入**：它们对同一帧的所有候选动作都是常数，不携带决策信息；早先版本的逐星负载槽 `S` 也随之移除。当前任务量和队列以 Mbit 缩放（除以 `1e6`），`E_BS` 除以 `10`，`T_left` 不缩放，`R_BS`、`R_LEOS` 分别除以 `2e7`、`1e7`，可用星上计算时间除以 `τ`。输入构成的这次重构与更早的实现不兼容，旧权重必须从头训练。

旧 BS 残余任务默认仍使用 `old_bs_policy='legacy'`，即下一帧按最大 BS
频率优先清算。`budgeted` 是面向高负载诊断的实验策略：按比例分配旧任务，
并将其单 BS 单帧能耗限制在 `old_bs_energy_budget_fraction * E_max_BS`
以内，使用预算允许的最高频率，剩余时间和能量交给新任务优化。它尚未成为
正式默认策略。

`L_mean=16 Mbit` 的第一阶段旧任务调度消融可运行：

```bash
python analysis/run_l16_old_bs_ablation.py \
  --frames 2048 --scenario-seed 42 \
  --policy-seeds 42 123 456 6283 \
  --variants legacy budgeted --workers 8 --device cpu
```

该入口固定环境随机流、分离策略随机种子，并保存逐 BS 能耗、能量队列、
物理队列、动作和候选审计轨迹。2048 帧结果只用于机制筛选；通过后仍需增加
环境种子并延长时域。

旧任务策略的数学依据、适用边界和跨帧反馈条件见
[`docs/old_bs_cross_frame_theory.md`](docs/old_bs_cross_frame_theory.md)。其中证明了
按工作量比例分配只在固定总频率下最小化最晚完成时间，并不天然最小化总
PAoI；同时给出了固定能量份额的容量下界、能量余量上界和更一般的新旧任务
联合 Lyapunov 形式。因此，当前 50% 只作为机制诊断点，不作为普适最优参数。

跨工作负载的筛选入口为 `analysis/run_old_bs_generalization.py`。它可以同时改变
负载和用户数，并将环境种子作为独立重复、策略种子作为环境内嵌套重复；汇总
不会把多个策略种子误当成多个独立工作负载。该入口还保存旧/新任务的分项
能耗、服务量和旧任务占用时间，用于检验理论文档中的跨帧反馈链。

阶段 A 的 48 次预注册运行已完成；25%/50%/75% 分别通过 8/12、10/12、
12/12 次严格筛选，因此冻结 75% 进入未见环境确认。完整结果与边界说明见
[`analysis/archive_202609/20260911_old_bs_generalization_results.md`](analysis/archive_202609/20260911_old_bs_generalization_results.md)，
阶段 B 方案见
[`analysis/archive_202609/old_bs_generalization_phase_b_preregistration.md`](analysis/archive_202609/old_bs_generalization_phase_b_preregistration.md)。

阶段 B 可由 `analysis/run_old_bs_pipeline.py` 自动编排。控制器会先补齐 2048 帧
筛选、校验固定设计和全部 60 组 JSON/NPZ 产物，再检查 30 个 `budgeted-75%`
运行是否全部严格通过；只有 30/30 通过才会自动启动 4096 帧确认。中断后用同一
控制目录再次执行原命令即可恢复。只查看当前状态而不启动仿真时加
`--evaluate-only`。

```bash
python analysis/run_old_bs_pipeline.py \
  --control-dir results/old_bs_pipeline/phase_b_current \
  --resume-short results/old_bs_generalization/20260911_101254_224191 \
  --workers 8 --device cpu

# 只审计和生成报告，不启动实验
python analysis/run_old_bs_pipeline.py \
  --control-dir results/old_bs_pipeline/phase_b_current \
  --evaluate-only
```

控制状态、可读报告及两个阶段的控制台日志分别保存在 `state.json`、`report.md`
和 `short.log`/`long.log`。流水线在本地进程内等待，不需要模型持续监控，也不会
消耗对话 token；如需退出 SSH 后继续，应由 `tmux`、`systemd` 或其他进程管理器
托管这条命令。

阶段 B 的 60/60 次 2048 帧运行现已完成。`budgeted-75%` 在能耗与能量队列
判据上均为 30/30 通过，但物理队列严格非增长判据只通过 22/30，因此流水线按
预注册规则停止且未启动 4096 帧。75% 相对 legacy 仍在三个负载的全部环境级
比较中降低 PAoI 代理、队列和 BS 能耗，故保留为机制基线，但不设为正式默认
策略。完整结果与下一步边界见
[`analysis/archive_202609/20260912_old_bs_phase_b_results.md`](analysis/archive_202609/20260912_old_bs_phase_b_results.md)。

下一代实验策略 `old_bs_policy='joint_dpp'` 会对每个卸载候选联合搜索旧任务
聚合频率并重新求解新任务频率，使新旧任务通过同一个虚拟能量队列价格竞争。
当前实现采用包含边界、解析驻点和时间转折点的有限频率集合，是可证伪的数值
近似，不声称连续域全局最优，也尚未成为默认策略。验证顺序、冻结种子和停止
规则见
[`analysis/archive_202609/joint_dpp_preregistration.md`](analysis/archive_202609/joint_dpp_preregistration.md)。
C0 的 9/9 次运行及缓存后性能复核已通过；结果见
[`analysis/archive_202609/20260912_joint_dpp_c0_results.md`](analysis/archive_202609/20260912_joint_dpp_c0_results.md)。
C1 的 36/36 次运行也已完成。当前 joint 相对 legacy 在低、中负载改善三个连续
指标，但在高负载 PAoI 基本持平，且在三个负载下都劣于 75% 机制基线；因此不
启动当前版本的 C2。完整负结果和后续 witness 方案见
[`analysis/archive_202609/20260912_joint_dpp_c1_results.md`](analysis/archive_202609/20260912_joint_dpp_c1_results.md)。
后续 witness 版本只加入阶段 A 已冻结的 75% 解析频率，使联合搜索覆盖现有机制
基线；它使用新种子重新筛查，方案见
[`analysis/archive_202609/joint_dpp_witness_preregistration.md`](analysis/archive_202609/joint_dpp_witness_preregistration.md)。
W1 的 36/36 次新种子运行已经完成。joint-w75 在 6/6 个“负载 × 环境”配对中
都同时劣化 PAoI 代理、物理队列和 BS 能耗，未满足预注册的效果必要条件；因此
不启动 2048 帧确认，也不再增加 witness、网格点或事后容差，终止当前联合搜索
路线。完整结果见
[`analysis/archive_202609/20260912_joint_dpp_witness_w1_results.md`](analysis/archive_202609/20260912_joint_dpp_witness_w1_results.md)。

网络为 LayerNorm + 两个等宽残差块。扩展输入后默认隐藏维度由 512 增至 640。回放采用均匀 `random.sample`，不是优先经验回放；只对实际进入卸载决策的用户计算监督损失，本地执行用户的无意义 `b` 位不参与训练。默认回放容量 1024、batch 64、训练间隔 5；至少积累 256 条经验才训练。

候选组合采用受限坐标搜索：以当前联合动作出发，逐个 BS 替换候选并重复有限轮次，避免原来的“各候选列表按同一下标截断”问题，同时控制笛卡尔积爆炸。默认最多 3 轮，它仍是近似搜索而非全局最优证明。

正式 `run_sweeps.py` 实验对 LDA1/LDA2 的 `J=4` 点固定使用宽候选窗口
`delta_init=delta_min=delta_max=0.5`。这是固定场景多种子消融支持的短期稳定性保护；
其他 J 值仍使用 adaptive delta，诊断脚本也不会被该正式 sweep 策略隐式改写。
每个任务日志、指标 JSON 和 sweep manifest 都会记录实际候选窗口策略。

候选评分与 BS/LEO 下层优化器共用同一组队列、PAoI、能量归一化系数。BS/LEO 优化器保留标量、向量化和多候选版本，用于数值交叉验证，不是可随意删除的重复代码。

## 参数扫描和统计口径

可选实验：Exp1_J、Exp2_L、Exp3_fUE、Exp4_K、Exp5_UAV、Exp6_Bc、Exp7_Bsat。无参数运行时仍只执行 Exp1、Exp2；其余通过 --experiments 选择。

每次扫描输出到新的时间戳目录 logs/sweep 和 results/sweep，包含配置、代码提交号、运行环境、任务序列哈希、逐种子指标、日志和图表。每算法/种子独立初始化；同一参数/种子共用任务序列并重置信道 RNG。

manifest 的 `runtime` 记录设备与线程环境（`dnn_device_request`、`cuda_health`、`thread_env` 与逐 worker 的 torch 线程数），它们是数值环境的一部分：同一提交、同一环境种子，换设备或换线程设置都不保证相同数字。受控 A/B 显示 COB/MTD 跨设备逐帧完全一致，而学习算法会因决策翻转产生分歧，详见 [`analysis/archive_202609/20260913_device_sensitivity_summary.md`](analysis/archive_202609/20260913_device_sensitivity_summary.md)。**同一次比较内不得混用 CPU 与 GPU 运行。**

- 默认 --view fixed_half：所有算法统一取后半段，保留全部成功种子；失败保持缺失，不填补、不因收敛慢剔除种子。
- --view raw：历史自适应窗口，保留全部成功种子。
- --view cleaned：历史筛选规则，仅供追溯/敏感性分析，不作为主要结论。
- delta_t 变小只是探索窗口诊断，不能据此宣称损失、策略或队列已经收敛。
- ci95 使用双侧 95% Student-t 区间半宽；n<2 时不可估计，保存为 NaN。
- 另保存同一种子下“其他算法减 LDA1”的配对差值及其 Student-t 区间，减少任务序列差异造成的方差。
- 固定后半段会做分块稳定性诊断，但诊断只提示、不删除成功种子。
- Q 原始存储单位为 bit，绘图转换为 Mbit。训练 Loss 以真实训练帧记录。

固定后半段也是预设的比较窗口，不是自动收敛认证；正式结果需要更长时域、完整种子和稳定性诊断。主统计窗口与原论文“学习算法稳态、启发式全程”的口径不同，不能直接把新表格当旧论文图的复现。

## 已修正项与剩余边界

常规测试现已覆盖：卫星积压单一来源、旧卫星逐星能耗约束、决策时刻状态一致性、卫星平均能耗分母、BS 跨帧残余、实际 Lyapunov 漂移、BS/卫星队列守恒、候选组合、掩码监督，以及三种优化器实现之间和稠密网格之间的数值一致性。环境在运行时也会检查队列守恒与逐星能耗。

仍需谨慎解释的边界：

1. 网络输入是**当前帧**的完整全局状态（全部 `I` 个基站的 `L_t、Q_bs、Q_sat、R_BS、R_LEOS` 与可用星上计算时间，以及 `E_BS、T_left`），逐用户信息没有被聚合掉，但仍有两个边界：卫星侧以每 `(BS, 用户)` 的账本积压表达，没有逐颗卫星状态；输入只含当前帧快照，不含显式历史轨迹。因此它是当前帧决策相关量的完整快照，**不是对跨帧问题马尔可夫充分性的证明**。早先版本的固定 `S` 个逐星负载槽已随输入重构移除。
2. 受限坐标搜索控制了计算量，但不等同于完整联合候选笛卡尔积。
3. 代码的逐用户/逐 BS 队列和跨帧卫星账本比论文中的聚合公式更细；重新实验后需要按实际实现统一论文符号与说明。
4. 当前 `Q_ref、PAoI_ref、E_ref` 已按重构后的 5 种子 × 200 帧未训练探索轨迹重新标定；稀疏能量项按非零活跃帧统计，并对尺度反馈采用对数空间阻尼。更改状态、目标函数或物理参数后必须重新标定，且不能把标定或冒烟测试当论文结果。
5. BS 能量采用长期平均约束对应的虚拟队列；`run_sweeps.py` 的高积压提示是稳定性诊断，不代表单帧物理能耗越界。卫星能量才按逐颗、逐帧硬约束检查。

测试通过表示上述工程行为和数值断言通过，不等同于已经复现论文中的全部曲线或证明算法全局最优。

## 版本管理

仅提交源代码、测试及必要说明。结果、模型权重、论文 PDF、PPT、缓存和本地审查备份均被忽略。曾被跟踪的结果/参考 PDF 从当前 Git 树移除，但本地文件保留，既有 Git 历史不重写。
