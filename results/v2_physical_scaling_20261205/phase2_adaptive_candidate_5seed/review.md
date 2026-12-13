# Phase 2 独立审核

**工程验收通过。** 本次 Manager 对 Worker 提交的候选逐项检查，复算独立于汇总程序。结论限于已观察场景的受控探索。[研究报告](report.md) 单独讨论假设和反例。

## 范围、来源与流程

- 发起会话 01a26813-7f54-7700-97ff-e3be743ab32d。agent-workflow-v2 共 16 个工单，9 次审核 FAIL，7 个文件经审核通过并项目内合并。未执行 Git 提交或推送。工作区原有 27 项变化全部保留，增加 6 个分析模块和 1 个测试文件。见 [工单与返工记录](provenance/workflow.csv)、[改动前](provenance/git-before.txt)、[完成后](provenance/git-after.txt) 和 [实验源码摘要](provenance/experiment.sha256)。用量只记录后端实际回传项，缺失不推算。
- 保留候选检查、测试及失败日志。返工涉及构造器参数和历史长度、重复候选参考人数断言、历史配置 K_p 复核、延迟测量引用映射、旧轨迹压力与回放索引、固定组覆盖距离、未更新帧 corrected 标签、图中刻度和图例。副本复用检查曾退出 143，保留 [说明](logs/reuse-retry-note.log) 并 [单独复验](logs/reuse-confirmed-1028c36b824441dd93402669d503a8ee.log)。未用失败候选生成正式数据。
- 222 个受保护源文件、1,926 个历史文件、原 Git 差异、暂存区与 HEAD 复核不变。见 [最终校验](logs/final-hashes.log) 和 [归档哈希](provenance/archives-before.sha256)。临时 Manager 登记结束后已与备份逐字节比对，[还原记录](provenance/registration-restore.json) 与 [登记前摘要](provenance/registration-add.json) 相符。
- Phase 1.1 的 science 和 manifest SHA-256 分别为 5b2d65880617340ea8136c8786180a0704abb4bcef03f0b39f8ace6dc2eee0a1 与 76a59d79503aa322e07516303481f9f0592f847e75659136b7ac2982926bc15f。核验 182 个清单条目和 120 条历史轨迹引用。[权重与输入复核](provenance/phase11-input-check.json) 涵盖五份初始参数和 20 组外生序列。历史控制组的 16,640 帧首轮路径按原方法重建并比对。Always_Restore 绑定 Phase 1.1 的组合版，Always_DropDuplicate 经其别名追溯到 Phase 1 的组合版。各自保留源身份与 receipt。
- [协议](protocol.json) 的 SHA-256 为 8f0a70395665384020e8fc91a4ba03c1c50d1e34ad4fda09d2033e1039a3cc68，运行前冻结，运行后重验。[科学清单](science.json) 的 SHA-256 为 247592fa35fa13c2f0cc105048dcb30e3e5cbb1ab463ece659012cd796867a38。正式轨迹在 chunks 下，复用路径按 source 定位到 phase1、phase11 对应的原目录。外部 P0 另见 [逐条核验](validation.csv)。

## 独立检查

| 检查 | 证据和结果 |
|---|---|
| 测试 | [既有回归](logs/preflight-regression.log) 35/35，[新增测试](logs/test-merged.log) 27/27。另以独立参考规则核对 [5,200 个合成状态 × 六组](logs/random-final.log)，完整掩码、顺序、门控和预算均一致。 |
| 退化与因果 | [三组 12 帧等价及未来扰动](logs/causal-final.log) 通过，覆盖关闭、开启回补、开启去重。扰动未来负载与信道前的八帧保持一致。[未提交结果扰动](logs/uncommitted.log) 不影响当帧判定。[历史首轮核验](logs/control-paths.log) 40 条。 |
| 运行 | 使用 systemd/formal-gpu.env 指定的 Python 3.11 与 RTX 4090，UUID GPU-9bd37703-4d1f-1565-6e12-6630229223e5。[宿主机预检](logs/host-preflight.log)、[正式运行](logs/run-063805.log) 和 [串行计时](logs/latency-065422.log) 分开留证，两次调用各自通过 scripts/formal_gpu_gate。 |
| 轨迹 | 新增 80 条 33,280 帧，历史 40 条 16,640 帧。所有正式轨迹逐帧比对外生哈希、状态及参数衔接、更新时刻和初始张量。每条长轨迹 57 次更新，S3 各 15 次且均在 [34,108)。独立重建含当前帧的需求、严格过去有效误差、门控和恢复动作。30 条全关闭轨迹与 MultiScale 的路径、动作、状态、参数和更新一致。[逐轨迹计数](provenance/independent-frames.csv) |
| 搜索与评分 | 49,920 帧共 774,870 次唯一评价，检查每帧首轮不超 5、总数不超 16、候选无重复、提交动作取已评价最小值及并列顺序。另从物理队列和虚拟能量队列重建二次漂移，叠加 30 个任务的加权罚值，独立核对所有提交动作的 True DPP。最大绝对差 7.11×10⁻¹⁵，原混合容差与舍入界均通过。[复算记录](provenance/independent-dpp.json) 未对每个未选动作重新调用下层求解器。 |
| 物理约束 | [S3 独立记录](provenance/physical-rf.csv) 含六组 3,840 个站星系统帧，每组过境 370 帧，100 Mbit 和 80 J 超限均为 0。全部正式帧原始硬违约为 0。 |
| 任务与窗口 | 重建到达、即时完成、跨帧完成事件和窗口截断，仅采纳窗口结束前的完成。与 [1,565 个独立窗口](provenance/window-check.csv) 比对主指标、两种完成率、两种 P95 与完成及删失数量。最大绝对差 2.85×10⁻¹⁴ 以内。[各指标误差](provenance/window-errors.json) |
| 统计 | [逐行复算](provenance/stat-reconciliation.json) 种子列、均值、样本标准差、区间、配对方向、相对变化和五项因子效应。94,055 行汇总、284,228 行配对、41,590 行效应通过。3,915 行分站键唯一。每个主指标有 1,269 行配对和 145 行效应。另核对 [340 条路径分歧和诊断](logs/diag-reconcile.log)。 |
| 计时 | [独占与前缀证据](provenance/latency_profile.json) 含八组，共 768 个前缀帧均一致。每组 32 个计时帧，CUDA 同步，按同一前缀复算 104 个分量汇总。未采用并发训练耗时。 |
| 交付 | [图表日志](logs/figures-070322.log) 记录 10 组 PDF 与 300 dpi PNG。已检查 PDF 渲染。相同结果在权衡图中会重叠，精确值以表为准。 |

可从 [审核记录](verification.json) 与 [总清单](manifest.json) 查验文件。汇总基于 29 个左闭右开窗口，全部使用五个历史种子，不删除反向或重复结果。路径分歧与开关频率属于机制证据，不能替代配对性能检验。


封存预检曾提前查找尚未生成的 verification.json，并把 P0 专用的 input_matches_baseline 列误作通用列。已调整检查顺序，并按场景与种子逐一对比 215 条 input_sha256 与 20 个 Baseline 摘要，同时核对 exogenous_verified 及 P0 专用标记。[预检记录](logs/manifest-precheck.log)
