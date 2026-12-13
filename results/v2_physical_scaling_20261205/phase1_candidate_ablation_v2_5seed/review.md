# Phase 1.1 独立审核

**验收通过。** 发起会话的 Manager 独立检查了 Worker 的变更范围、原始数据、逐帧状态、统计与计时。验收针对协议执行和数据一致性，不代表所有改动都提高性能。没有改动默认策略、历史结果或权重，没有提交或推送 Git，没有进入第二阶段。

## 可复查的验收证据

| 检查 | 实测结果 | 证据 |
|---|---|---|
| 工作区 | 原 10 个已修改文件和 10 个未跟踪文件保留，原 diff 二进制摘要未变。新增 6 个实验模块与 1 个测试文件 | [初始状态](provenance/git-before.txt) · [结束状态](provenance/git-after.txt) · [新增源码 SHA-256](provenance/experiment.sha256) |
| 封存边界 | 215 个既有源文件、1,700 个归档文件逐一复核。覆盖 Step1、Step2、M2、M3、P0、Phase 1 和 advisor | [原始哈希](provenance/archives-before.sha256) · [结果](logs/final-hashes.log) |
| 测试 | 原有 97 项回归和新增 15 项测试均通过。独立 4,500 个随机状态 × 4 种方法、40 个完整 16 动作合成决策均通过 | [旧错复现](logs/before-fix.log) · [回归](logs/prior-tests.log) · [新增](logs/unit-final.log) · [随机](logs/random-a20bd98d298849eda7b73aa2ad0f1bb2.log) · [预算](logs/fixture-a20bd98d298849eda7b73aa2ad0f1bb2.log) |
| 复用 | 验签旧 80 块，原 101 项绑定源码一致。20 组外生序列、5 份 HierAttn 初始权重、RF 协议、P0 引用完全匹配。旧 Baseline 和 MultiScale 仅引用，旧负载两组按原身份另列 | [复用核验](logs/verify-reuse-final-5d89bd5f64b145ee8c0f84d611c5f101.log) · [原始绑定](science.json) |
| 同状态回放 | 16,640 帧状态一致，3,377 帧重新求解新旧路径。独立按前态、完整 mask、原排序、真实强制路由和原优先级复算，与脚本逐帧交叉核对 | [漏项](provenance/independent-restoration.csv) · [新解](provenance/independent-matched.csv) · [对账](provenance/cf-verification.json) |
| 正式闭环 | 新 40 条 + 复用 40 条，共 33,280 帧。核对压力量纲、首轮顺序、预算、路径唯一性、最优 true_dpp、跨帧状态和权重、更新窗口及物理硬限。另审核旧两组 40 条，六组共 49,920 帧 | [运行](logs/run-052856.log) · [独立检查](provenance/independent-frame-check.csv) · [逐帧](frame_diagnostics.csv) |
| 任务和统计 | 1,130 个窗口逐一核验 9 项指标。从任务出生记录及后续清算事件重建，按实际清算帧与窗口末端比较。积压最大差 2.85×10⁻¹⁴ Mbit 以内，其他 8 项差为 0。2,610 条分站记录复合键唯一 | [逐窗](provenance/window-check.csv) · [最大误差](provenance/window-errors.json) · [分站](stations.csv) |
| 配对与效应 | 从分种子值复算全部 51,512 条汇总、62,366 条配对和 19,338 条效应，含区间、方向、胜平负与相对变化。每个核心指标有 440 个对照和 87 个效应 | [复核](logs/stats-reconcile.log) · [外部检查](provenance/external-comparability.csv) |
| 串行测量 | 独立门禁、独占 GPU 进程、安静物理核、CUDA 同步。首次测量通过，未归因忙碌比例最大约 0.14%，低于 5%。4×96 帧按 M3 科学字段精确匹配，逐帧重算 44 条组件统计 | [验收记录](provenance/latency_profile.json) · [逐帧计时](latency_frames.csv) · [复核](logs/window-reconcile.log) |
| 图表 | 从正式表和 S2 轨迹生成 8 组 PDF 与 300 dpi PNG，核对图像、单位、图例及分窗。图 3 为各种子先在 16 帧内计算份额再取均值，图 8 为单种子实测均值 | [图表目录](figures/) |

## 统计口径与边界

1. 可选人数使用 Python round 对总预测取整，扣除强制人数并裁剪到 [0,N]。压力按站累加非本地正工作量和帧前 BS 物理积压，单位为 bit，平局取最小站号。稳定保留原排序。人数相同而完整 mask 不同的动作可以共存。负载动作重复时，普通前缀恢复 k+2，多尺度恢复原顺序的 6 人前缀。再次重复则不增加评价。原路径中的 load 来源只标独立动作，首轮按精确分数和行优先 mask 排序。restored_candidate_k 记录尝试回补的截断人数，original_candidate_restored 只在真实新增时为真。
2. load_first_win_rate 和 load_selected_rate 的分母是全部帧。后缀 given_proposed 和 given_unique 分别按提出次数和独立保留次数。零分母留空。旧 S3、seed 42、组合方法过境 74 帧，复算为 18/58、6/58，新版为 17/57、5/57。Baseline 和 MultiScale 的条件概率留空。11 条仅部分种子有分母的汇总限于 overlap_given_multiscale 和 restored_given_duplicate，标明实际 n，不报五种子区间。
3. 正工作量本地、BS、卫星分配之和等于出生任务数。per_seed.csv 中 completed_users 按窗口出生且窗口内完成的站号与用户号去重，same_frame 和 cross_frame 两组用户可能重合。任务数则互斥。frame_diagnostics.csv 的 unique_users_completed 按实际完成帧合并当帧和此前出生任务去重，可包含窗前出生者。右删失下界不等于完成时延估计。软能耗列按站帧超过 180 J 统计，与物理硬违约分开。
4. corrected_label_rate 按搜索 successful_moves 大于零的帧占比计。S3 窗外不入 fastSD 回放。online_corrected_ratio 按实际训练抽样次数计，重复抽样也计入分母。learning_divergence.csv 比较每条修复轨迹和旧版的首次分歧帧及分歧次数，空白表示无分歧。
5. 每个场景以同种子配对，双侧 Student-t 临界值 2.776445。差值绝对值不超过 1e-12 记平。relative_pct 以配对差均值除以相同种子右侧均值的绝对值，分母为零留空。纯描述量 direction=descriptive 时，wins、ties、losses 依次记录正、零、负次数，不能解读为性能胜负。分站表以 scenario、seed、method、window、station 为唯一键。最差站编号是分类值，不平均编号。
6. 长窗含 full512、cold64、transition64、warm、second_half。S2 另含四个 128 帧阶段和三次迁移后的 16、32 帧。S3 含 continuous_all、pass_window、pass_early、pass_late。29 个窗口均左闭右开，起止见 analysis/phase11_metrics.py 的 WINDOWS。S1/S2 前缀与重叠窗口不得当作独立样本。C_trueDPP_b16 为外部方法，未用于因子编码。
7. 串行组件中的 candidate_generation_ms 汇总 TopK 构造、首轮、优先级和邻域生成，score_batch_ms 包含候选求解与评分，commit_ms 包含提交、环境更新及审计。决策、在线训练和整帧是不同范围的耗时。实测时记录生成组件的开销也在计时内。

## 工作流和复现

共 18 个 v2 隔离工单，11 次退回留证，7 个最终文件逐个审核后通过项目内合并。退回项涉及越界多写模块、测试预期、旧清单键与身份、线性和精确评分混用、浮点运算顺序、计时回调、分母与统计方向、制图写表及分窗和布局错误。没有合并被退回的候选。部分 Worker 用量为 partial，无法据此给出全链费用。临时 Manager 登记已移除，共享配置逐字节恢复。[审核明细](provenance/workflow.csv) · [恢复凭据](provenance/registration-restore.json)

在原项目根使用 systemd/formal-gpu.env 指定的解释器与 UUID，保留 RF 输入依赖路径和单线程数学库设置。按顺序执行下列模块，正式计算与串行测量均由宿主机运行且各自调用 scripts/formal_gpu_gate。旧版结果只读，六组来源由 science.json 的 source、source_method、chunk、identity 共同定位。新目录已有正式结果，复查优先使用清单和已有记录，不要在归档原地重新生成。

```bash
set -a
source systemd/formal-gpu.env
set +a
export PYTHONPATH="$PWD/tmp/spaceagent-rf-input-d7bfb6d29b6e/src:$PWD/tmp/spaceagent-rf-input-d7bfb6d29b6e/deps"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PYTHON_BIN" -B -m unittest tests.test_phase11
"$PYTHON_BIN" -B -m analysis.phase11_run --verify-reuse
"$PYTHON_BIN" -B -m analysis.phase11_replay --workers 16
"$PYTHON_BIN" -B -m analysis.phase11_run --workers 16
"$PYTHON_BIN" -B -m analysis.phase11_latency
"$PYTHON_BIN" -B -m analysis.phase11_metrics
"$PYTHON_BIN" -B -m analysis.phase11_figures
```

