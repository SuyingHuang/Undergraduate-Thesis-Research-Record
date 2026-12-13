# Phase 3C 独立工程审核

**工程验收 PASS。五项主检验均未通过 Holm 校正。默认旗舰保持不变。** 工程结论只适用于本目录封存的输入、运行源码和权重。没有开展下一阶段。

## 职责、工作流及文件保护

Manager 以本次发起会话 01a26813-7f54-7700-97ff-e3be743ab32d 登记、审核和合并。通过项目指定共享 v2 入口，Worker 使用独立副本，每单限定一个文件。按本轮明确授权备份、临时添加并移除该 Manager，配置恢复前原始哈希及恢复后哈希均为 8725d6479a5435c8bcf60c0eb352137f5c44c85aac9e01bf1f3ac2408b98c3c7。未改路由和后端，全部工单走 codex_cli。未使用 DSH，未执行 Git 提交或推送。

56 个工单，26 次审核通过并项目内合并，30 次 FAIL，其中 27 次有后端 429 记录。合并覆盖 19 个实验模块及 6 个测试文件，其中预测模块在首次合并后又有一次授权内的后处理修正。[完整工单表](provenance/jobs.csv)逐单列出父子关系、后端、状态、哈希、用量和原因。每单凭证位于 provenance 下的完整 ID 子目录。审核读取真实工作流证据、作用域和内容差异，并核对合并字节，后处理补丁从首次合并字节重放。用量按后端返回的输入、缓存命中和输出分别汇总，缓存命中属于输入的一部分。未返回的成本和写缓存量未知。见[工作流汇总](provenance/workflow-summary.json)。

| 授权范围 | 通过的 Job ID |
| --- | --- |
| analysis/phase3c_inputs.py | 35092d05bd5542a19d48ca89b99c0dd4 |
| analysis/phase3c_online.py | 23cb5fc678254017bae182c3e25f7cd7 |
| analysis/phase3c_policy.py | 847f9ffd545e4757804f2412fd2ac049 |
| analysis/phase3c_run.py | 940b0759a4784c81835d742846225cc3 |
| tests/test_phase3c_statistics.py | 090f444f2a6149e29dd44b5c8dc3cc66 |
| tests/test_phase3c_policy.py | 866e5f5ce4cf4be9a7e4f6e52dd04c13 |
| tests/test_phase3c_replay.py | a9d0178f19904d3ead3f7a260359da11 |
| analysis/phase3c_verify.py | 984f3aa5e8804fc58d02bae0e837b456 |
| analysis/phase3c_history.py | a6ad59eb65a6443bbb6969d4ff8fc7ba |
| analysis/phase3c_figures_dynamic.py | ccd23b77cf80440cb00f8dd64ab7ad64 |
| analysis/phase3c_states.py | 6c01cfef65ef46beaacd930a44701cfb |
| analysis/phase3c_replay.py | 9ccac39e885147e0838013b07b90024f |
| analysis/phase3c_diagnostics.py | 2e80599b16544f358116704cb560bcb1 |
| analysis/phase3c_counterfactual.py | 137eda3b6f834fa483120e8bb6c002d7 |
| analysis/phase3c_drift.py | a2a4050fc39349759d83fe67a29ed65e |
| analysis/phase3c_figures_learning.py | 39df1d0ccb60416fac4b57ea9a34b007 |
| tests/test_phase3c_online.py | aacdb8d12c634842aa9dd9536b991432 |
| analysis/phase3c_latency.py | ac5035e68155428398bed2add30d3e13 |
| tests/test_phase3c_inputs.py | 046576bacb2c4d7f8ba696d915d3b333 |
| analysis/phase3c_figures_cf.py | 62f2406762564c849dd6e5b6483d6d2a |
| analysis/phase3c_statistics.py | e19cbb86e6be4b088a9beb91c7bd72ca |
| analysis/phase3c_metrics.py | 307f180558964a3d96c6cbc999dc3cb5 |
| analysis/phase3c_prediction.py | 15bb1e4201d7420c9d490210e4deba61 |
| tests/test_phase3c_diagnostics.py | a30605869c7f44d5a43a5504e32209f5 |
| analysis/phase3c_figures_system.py | 34b9dfdce3dd46ad928fa366ca76a4b2 |
| analysis/phase3c_prediction.py | de0b69826ebd4e56b45a7588ad9108fa |

Manager 的独立核查、分析记录、报告和归档仅写在本阶段结果目录。项目基线 HEAD 8086fcb7b4b0a5aea09fbaf91c1d8dd0d257fca7，原有 64 个工作区条目保留，新增 25 个实验源码和测试条目。Git 已跟踪差异及暂存差异 SHA256 前后一致。原有 253 个受保护文件、4,135 个历史归档文件复算全部通过，未覆盖权重与旧轨迹。[历史文件清单](provenance/archives-before.sha256)和[受保护文件](provenance/protected.sha256)按项目根路径解释。

## 证据链

| 核验 | 判定依据 |
| --- | --- |
| 父归档 | 按给定四个 SHA256 验证 Phase 3B，复验 1,178 个文件凭据、560 条轨迹和 286,720 帧，以及五对主干与名额头。[父身份](provenance/parents.json) |
| 预注册 | [协议](protocol.json)及[摘要](protocol.sha256)冻结 197 个运行文件、16 个方法、80 个外生序列、抽样、窗口、学习率和主要比较。冻结前草稿继承的 3B 总更新次数及固定头文字已在 v1.1 修正，保留原草稿。没有正式结果驱动的变更。 |
| 输入 | [新旧交集](provenance/overlap.json)、[输入审核](input_audit.csv)、[逐帧签名](provenance/inputs.json)。物理协议 S1 与真实负载标签分别记录。逐帧核对工作量、信道、同环境初始状态及跨场景总量。 |
| 正式运行 | [科学清单](science.json)严格绑定全部 1,280 个 chunk，每条神经轨迹绑定起始快照和 57 个提交后边界。无轨迹断点拼接或正式失败。神经计算由指定 RTX 4090 运行，原 C 对照为 CPU。 |
| 路径与物理 | 独立从完整掩码重建排序、可选容量、候选槽位、门控、整数分配和最低评分，核验初始状态、每帧连续性、计算与能耗约束。用队列平方变化和罚值重算目标，最大绝对误差 5.78e-14 以内。655,360 帧硬违约为零。见[逐轨迹核验](provenance/trajectory-check.csv)。 |
| 同步学习 | 初始 64 帧在同人数来源四格内决策一致。全部 68,400 次主干更新核对了真实帧号、优先回放 RNG、64 帧集合、更新窗口和签名。18,240 次名额头更新另从动作与决策前状态重建标签，按已验证批次与正确主干版本在 GPU 重演，特征哈希、损失、梯度范数、Adam 更新后权重精确一致。[独立更新重放](provenance/head-replay.json) |
| 任务指标 | 独立用任务归属和实际完成帧重建 29,440 个环境窗口和 88,320 条站窗。两类 P95/P99 及完成率最大差为 0，其他核对字段最大绝对差小于 4e-13。[误差记录](provenance/window-errors.json) |
| 共同状态 | 80 个 C 教师输入组、15 种模型、6 个时点，校验快照和预测表发布字节，按教师提交行动复算常数参照、非零分母与 Bias。对 14,720 个漂移窗口重算自身提交误差。[教师复核](provenance/prediction-check.json) |
| 反事实 | 两组各 5,120 个错位抽样状态，从绑定的提交前快照和特征核对 A 与母轨迹的完整路径、动作和分数。独立检查四分支名额、顺序、唯一预算及所有目标差和区间汇总。额外 655,360 次评价单列。[复算明细](provenance/cf-recheck.csv) |
| 统计 | 184 个原场景窗口、16 个按突发时长合并窗口和 16 个动态等权窗口。185 个数值指标，独立复算 639,360 条摘要、4,795,200 条配对、279,720 条因子效应的环境及模型值和区间。主检验独立复算 df=4 双侧概率、Holm 和 32 种符号翻转。[对账](provenance/stat-reconciliation.json) |
| 计时 | 48 组从 0 到 319 帧，前缀与正式科学字段一致。独占会话未拒绝任何试次。逐项重算 3,072 帧的均值、分位数、最大值和达标率。[复算](provenance/latency-recheck.csv) |
| 图表 | 实际查看 18 页 PDF 的渲染预览，核对表头、单位、对照及图例。隔离目录重新从 CSV 渲染，18 个 300 dpi PNG 和绘图数据 CSV 哈希一致。程序检查未发现标签重叠。图 11、12 逐帧波动密集，精读宜放大 PDF 或使用同名数据表。[图表核验](provenance/figure-audit.json) |

## 测试与保留的异常

正式运行前 247 项既有回归（206、34、7）和 38 项新增测试全部通过。含隔离候选测试，正式执行只加载已审核合并的运行模块。合并后 38 项整体重跑通过，不重复计数。见[启动前测试](provenance/before-launch-tests.json)、[命令及退出状态](provenance/systemd-units.csv)与 logs。Advisor 旧测试初次缺 pytest，从隔离依赖路径复验。

- 限流导致部分 Worker 虽有完整候选仍被 v2 判 ERROR，全部保留 FAIL 并重新验证。原验收还发现开发信道绑定、输入合法共享、计时绑定顺序、母方法选择和绘图数据域及 CF2 交互符号问题。合并前均修正或重新核验。
- Manager 短轨迹复核首版误用了 512 帧数量，另一次参数签名漏换行。修正复核代码后，历史和正式核验通过。没有放宽容差或更换数据。
- 漂移分析占用目标卡时，共同教师评估与独立更新复算各被 GPU 门禁阻止一次，随后分时重启。新 C 教师没有神经方法专有的 forced_sat_mask。后处理单 de0b69826ebd4e56b45a7588ad9108fa 从真实状态重建合法路由，A0 r0 全部 512 帧先验收，再完成全量评估。原始版本在 [修正前副本](provenance/post-analysis/15bb1e4201d7420c9d490210e4deba61.before)。Manager 首轮常数复算还发现 A4 r1 必须将分站中位数裁剪到可选容量。按原协议复算后通过，原评估结果无需修改。
- 渲染环境将 semibold 映射为 700 字重，人工预览和重复渲染均已核对。没有删除异常长尾、不利种子或未过检验的比较。GPU 实测和基于参数量的理论估计在报告中区分。

## 复核入口

从项目根使用 systemd/formal-gpu.env 固定的 Python 及 scripts/formal_gpu_gate。保留指定的 SpaceAgent 依赖路径。已封存目录优先只读核验。先用 [协议哈希](protocol.sha256)检查 protocol.json，再使用 analysis.run_v2_milestone3_realistic.read_sealed 读取 manifest.json、verification.json 和 science.json，按相对路径、字节数与 SHA256 逐项核对。manifest.json 排除自身，整个文件的外部摘要在交付消息中。若需要完整重新生成，应在独立项目副本使用同一相对路径，避免修改本归档。

[运行命令](provenance/commands/)按阶段和实际 UTC 启动时分秒命名，环境见[软件记录](provenance/software.json)。正式执行入口为 analysis.phase3c_run，独占计时为 analysis.phase3c_latency，离线提取及核验为 metrics、history、diagnostics、prediction、counterfactual、statistics 和四个绘图模块。计时、特征和预测的 GPU 作业均需逐项通过门禁。
