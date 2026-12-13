# Phase 3A 独立审核

**工程验收通过。** 科学结论有明确边界，见 [报告](report.md)。本次只实现和运行 Phase 3A。结果保存在独立目录，不覆盖旧实现、旧权重或封存身份。

## 身份和范围

- 发起 Manager 会话为 01a26813-7f54-7700-97ff-e3be743ab32d。共享 agent-workflow-v2 使用 Codex 路由，19 个工单记录、7 次 FAIL、12 次 PASS 并合并。检查隔离副本、变更文件、签名、使用量、审核者及项目实际落地哈希。[审核与返工表](provenance/workflow.csv) 保留原后端用量，未知值没有补算费用。临时登记和程序路径变更已恢复，配置与原备份按字节比较通过。
- 保留已有 34 项 Git 工作区变动，只新增 11 个实验模块与 1 个测试文件。[原状态](provenance/git-before.txt)、[落地后](provenance/git-after.txt)、[新增文件哈希](provenance/experiment.sha256)。无提交、推送或默认策略变动。独立重算 229 个受保护文件和 2,220 个历史文件哈希，另查 HEAD、已跟踪差异、暂存区和工作区清单。[校验日志](logs/final-hashes.log)
- [前序审计](provenance/parent-audit.json) 复核 Phase 1.1 与 Phase 2 的 382 条清单记录、300 条轨迹引用及原报告中的关键观察。Phase 2 的 protocol、science、manifest SHA-256 分别为 8f0a70395665384020e8fc91a4ba03c1c50d1e34ad4fda09d2033e1039a3cc68、247592fa35fa13c2f0cc105048dcb30e3e5cbb1ab463ece659012cd796867a38、9cba1ca720f3bb419ba33c51c5459c220f6bcf351ca55a3a54459efe222ce0d3。
- [预注册协议](protocol.json) 在正式启动前冻结，SHA-256 为 8682d879f3fcd386aff4f865359e02ae004772ab312de40f6f5089f274d3ac69。运行代码和历史依赖绑定于 protocol.runtime_sources，新负载、策略适配与正式执行器在启动前已合并并冻结。独立的计时、汇总和绘图代码在并发运行期间完成审核，没有参与实验决策。原始轨迹和清单保留真实来源。[科学清单](science.json) SHA-256 为 3a74a1fb2fcd6ec9fecf374a324ee5bca46905cf5d9528baeda690923a23f6ad。

## 独立复算结果

| 检查范围 | 结果与复核入口 |
|---|---|
| 种子与训练来源 | 查阅 M2 训练与验证分割、教师 7042、7123、7456 的原标签和历史实验清单，未发现与新增 workload 和 channel 种子冲突。新输入逐帧哈希与教师全部 512 帧及 Phase 2 二十组输入均无重合。每份 M2 权重重新核对文件、参数数量和 tensor 哈希。[权重绑定](seed_bindings.csv) |
| 输入构造 | 独立用站索引和显式时间函数构造全部 40,960 帧，再与专用模块逐帧比对。五个固定场景和三个动态场景使用相同环境的基础扰动与信道，跨场景逐帧总量差最大 2.39×10⁻⁷ bit 以内。所有非本地任务 BS 与 LEO 最长传输分别约 1.292、1.647 秒，均小于 5 秒。调用原可行性检查。[核对](logs/input-vs-reference.log) · [原始输入哈希](provenance/inputs.json) |
| 因果与测试 | [既有回归](logs/prior-full-073539.log) 132/132，[新增测试](logs/candidate-074040.log) 6/6，均无跳过。Manager 在项目根加载隔离候选测试，使用实际落地路径验证接口，合并后文件内容一致。覆盖历史 S1 六方法精确短轨迹、身份篡改、未来负载扰动和轨迹重置。门控需求仅截至当前帧，预算误差只在已提交且有可选用户时追加。另按完整轨迹逐帧重建历史，未发现使用未来观测。 |
| 正式运行 | 使用 systemd/formal-gpu.env 指定 Python 3.11 和 GPU-9bd37703-4d1f-1565-6e12-6630229223e5。宿主机 [预检](logs/host-preflight.log)、并发正式运行与独占串行测量各通过 scripts/formal_gpu_gate。20 个进程按环境分配，组间独立初始化。C 保持 CPU。原始执行日志 [formal](logs/formal-074423.log) 中 480 条 DONE，无中断或替换。 |
| 全程轨迹 | [逐轨迹审核](provenance/trajectory-check.csv) 对照 protocol 及最终 480 个 chunk receipt 复查。六方法同输入和初始物理状态，参数衔接、原 M2 绑定与回放抽样校验通过。400 条神经轨迹各 57 次更新，合计 22,800，C 零次。全部 245,760 帧的 3,932,160 次评价逐帧不重复，提交动作属于已评价最低分，硬违约 0。 |
| True DPP | 独立从帧末 BS 和卫星物理队列及能量虚拟队列分别平方，以扩展精度重建 Lyapunov 函数，差分后叠加当帧 30 项任务罚值，最大绝对差 5.78×10⁻¹⁴ 以内，另核对原混合容差、舍入及状态检查。覆盖全部已提交动作。未对全体未选候选再次运行求解器。 |
| 窗口与分站 | 从到达、即时完成和跨帧结算事件重建窗末观察集。5,760 个窗口和 17,280 个分站键逐一对照，三主指标、完成率、完成与删失 P95/P99、站点工作量、罚值、能耗、份额和积压复核通过。[各字段最大误差](provenance/window-errors.json) |
| 统计 | [独立校对](provenance/stat-reconciliation.json) 183 个数值字段、113 组场景窗口组合，含 96 组原始窗口、16 个突发时长组合及一个动态均值。重算 124,074 行汇总与 310,185 行两两差、模型分组、方向、样本标准差、配对区间及相对百分比。最差站编号和窗口边界属于标识字段，数值汇总不作科研解释。 |
| 机制 | [独立门控检查](logs/event-audit.log) 覆盖两个门控臂 81,920 帧和全部开关计数，复核突发开关与迁移到达。分站分配二次核对 204,800 帧，按完整动作、可选排名及各站名额重建分类，核对累计目标差。[分类复算](logs/quota-check-085613.log) |
| 同状态 | [母分支核对](provenance/counterfactual-check.json) 固定抽样 80×64，复算母状态哈希、完整路径和每个 active_score、评价批次、分支最优、分档分母、平局和损失。OFF、ON 两支各自最多 16 次。没有改变后续模型或状态。预设取样与每八帧更新在时间上对齐，解读限于这些决策前状态。 |
| 延迟 | [独占与占用信息](provenance/latency_profile.json) 记录 18 组各 96 帧前缀精确匹配，CUDA 同步和同轮串行测量，未拒绝任何试次。复算 576 个计时帧、162 组分量统计，含异常长尾。 |
| 图表 | 13 组 PDF 和 300 dpi PNG 逐份核对。生成环境缺少 semibold 字重时使用 700 字重，已核对 PDF 渲染，重合标记以 CSV 精确值为准。 |

## 失败与恢复

首个 v2 工单因共享程序路径失效退出 125，零文件变动。获授权后临时指定现用 0.177.3。早期隔离副本目录参数遗漏末尾斜线，导致输入模块不全、策略模块缺失、测试签名不符。已按原工单返工。计时首次试算发现 Always_DropDuplicate 首轮计时遗漏，动态试算发现跨块读取关门时间，制图试算发现混用了总体与分组行。三者均已在分析模块修正。首次原回归缺 SPACEAGENT_ROOT 跳过 14 项，指定项目冻结的依赖目录后全套重跑。首个独立核验脚本提前读取尚未生成的 science 变量，纠正核验顺序后复查全部记录。模拟绘图数据缺模型标识和动态汇总行的两次错误也保留在 logs。核验与绘图返工没有修改正式轨迹或冻结规则。共享配置按授权恢复为原字节，因此原有 Codex 0.173.0 路径缺失的问题仍在。

## 复核方式

先核查 [总清单](manifest.json) 的 artifacts 相对路径、字节数和 SHA-256。使用 analysis.run_v2_milestone3_realistic.read_sealed 读取 science 与 verification，按 science.chunks 对每条原始轨迹调用 check_receipt。逐帧完整输入和各候选掩码在 records 及 search_record.candidate_path 中。可直接对照 [逐窗口独立值](provenance/window-check.csv)、[逐站独立值](provenance/station-check.csv)、[全部反事实配对](counterfactual_states.csv) 和 [验收记录](verification.json)。重算时使用单独工作副本，避免重写封存文件。

