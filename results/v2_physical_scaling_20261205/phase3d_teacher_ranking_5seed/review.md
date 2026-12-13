# Phase 3D 独立工程审核

**结论为本阶段工程验收通过，保留一项历史测试缺档限制。** 旧 CLI 测试未执行，不能表述为完整回归零跳过。本文记录 Manager 的独立复核，科研判断与默认入口变更分开处理。未变更默认旗舰，未进入下一阶段。

## 范围与身份

- Session 与 Thread 均为 `01a26813-7f54-7700-97ff-e3be743ab32d`。按本次单独授权临时登记，结束后与备份逐字节相同，SHA-256 为 `8725d6479a5435c8bcf60c0eb352137f5c44c85aac9e01bf1f3ac2408b98c3c7`。派单使用项目共享 agent-v2。28 张工单均由 codex_cli 执行。项目原定暂停 DSH 期间没有路由至 DSH。未变更后端或路由。
- 派单前后 Git HEAD 为 `8086fcb7b4b0a5aea09fbaf91c1d8dd0d257fca7`。原 89 条工作区记录保留。未暂存、已暂存 diff 哈希未变。仅增加 19 个实验模块、6 个测试及本结果目录。没有 Git 提交或推送。
- 受保护 219 份源码和相关文件、8,232 份历史归档逐文件 SHA-256 一致。复核历史 3C 四个指定身份、3B checkpoint 清单、1,280 条旧轨迹、655,360 帧及五对初始权重。核查记录见 [历史证据](provenance/parents.json)、[输入交集](provenance/overlap.json) 和 [模型](checkpoint_manifest.json)。
- 每个工单的 order、实际 changes.diff、Worker 输出、review_inbox、verify、verdict 与已合并回执存于 provenance/工单号。独立还原全部补丁，包含已被替换文件的前版。用量为后端上报值合计，输入 21,659,111 token，含缓存输入 20,078,336，输出 314,323。缓存写入、金额和 Manager 成本未知。见 [工单详情](provenance/jobs.csv)。

## 独立复核

1. 运行前冻结 224 个运行及受保护文件哈希、1,200 个任务、五项检验、访问和条件枚举方案。检查全部工作量、信道、初态及真实路线可行性。每条神经轨迹从 M2 独立初始化，使用五个对应的 3B 初始头。仅 Station 两组读取名额头。五种教师未使用神经随机流。
2. 宿主机 GPU 为 NVIDIA GeForce RTX 4090，UUID `GPU-9bd37703-4d1f-1565-6e12-6630229223e5`。使用 systemd/formal-gpu.env 的 Python 3.11 和 scripts/formal_gpu_gate。正式、计时、独立神经复现分别留存门禁。全部 800 条神经轨迹使用 cuda:0，400 条教师轨迹 CPU。未用离线额外评分指导正式决策。
3. 从每条封存记录独立重建输入身份、首轮行动、C 系列计划和实际翻转、严格接受和预算截断、动作评分、状态链、资源约束、更新批次及参数哈希。全部 614,400 帧各 16 个唯一行动，主干 45,600 次更新，t=63 首更、511 末更。名额头无更新。True DPP 独立数值对照峰值差 2.31×10⁻¹³。无物理硬违约。见 [逐轨迹复核](provenance/trajectory-check.csv)。
4. 按到达帧归属解析跨帧事件，在每个窗口末截断，复算 27,600 行窗口、82,800 行分站，机会差距、完成率、P95、P99 均一致。独立复算 622,080 行均值、4,354,560 行配对、124,416 行教师及 456,192 行神经效应，核查全部主要检验原值、分组、区间、符号翻转和 Holm。P1 常差触发 SciPy 精度警告，零值约定与精确检验单独说明。[窗口误差](provenance/window-errors.json) · [统计复核](provenance/stat-reconciliation.json)
5. 独立读取 CF1、CF2 共 20,480 个母状态的封存路径和评分，核对反事实身份、候选路径、行动、跨分支同掩码得分、960 个排列、共同状态教师及名额匹配。逐时间边界载入 10,240 个神经母状态的原权重，在指定 GPU 执行并核对站级特征字节、排序 logits、人数和名额概率。无母轨迹写回。见 [逐状态 GPU 证据](provenance/gpu-replay.json)。
6. 独立生成站内及跨站交换集合，核对 656,110 和 349,561 个交换、512,000 对等量抽样。以全局可选位置组合后筛固定名额，核对 80 个状态的 259,925 个合法组合和最优路由。核对 2,083 批评分、封存、已评行动、条件最优值及理想分支。核验依赖原联合求解器和逐行动物理检查，没有另写一套物理求解器。批量评分与逐行动参考在历史开发状态逐项一致。
7. 45 组独占前缀共 14,400 帧匹配正式记录。M3 资源检查接受首轮试验。独立复算 2,880 帧的各分项、窗口、更新标志、均值与分位数。并发性能不用于部署结论。详见 [串行独占证据](provenance/latency_profile.json) 与 [资源](resource_usage.csv)。
8. 21 组 PDF、300 dpi PNG 及 CSV 已按源表重绘、核数和检查文字布局，逐图检查 PDF 预览。[图表复核](provenance/figure-audit.json)。初始 PDF 的字体不兼容、图 1 和 14 的局部间距及重绘差异均保留。最终使用 DejaVu Sans，图 1 留足下边距，图 14 加宽。清理对数轴时的警告发生在保存后，已查成图。

## 测试、失败与恢复

- 合并后重跑 51 项新增测试，全部通过。既有回归 206、3C 38、advisor 7、搜索相关 70 项通过。搜索相关另 1 项 `tests.test_solver_search_diagnostics.StaticDiagnosticTests.test_real_cli_smoke_writes_every_required_table` 因原 `tmp/solver-objective-diagnostic-20261201/reference` 缺失，由旧 skipUnless 跳过。没有伪造参考数据、修改断言或改变测试门槛。
- 两张 FAIL 均已返工。15798eef 的单次交换达到条件最优标记错误，dcc3ba73 改为比较实际最佳分数。59500597 的分站列名不匹配，5ba4c4a8 适配实际字段并补分母。另有 d640524c 的教师核验在 9200bca5 补强强制路由边界。新输入进入正式运行之前完成这些更正。
- 失败探针原样保留。runnerprobe 在隔离目录触发模块原路径校验，合并依赖后 runnercheck 通过。sumprobe 暴露上述分站问题，sumprobe2 通过。fig-x、fig-final 的合成 CSV 测试先后缺字符串转换和五组敏感性字段，补全后 fig-final2 通过。图表最终版敏感性字段核验在合并后补测。cfc-dev 提前读取仍在生成的样本，cfc-dev2 及完整 cf-proof 通过，修正独立计数器中 C 与 C0/C3 的分类。首次 layout 因字体环境重绘哈希不一致而失败，经过 layout2、layout3 复查。正式闭环未剔除或替换任何种子。
- 结果只对既定模型、外生生成器、S1 与本次预算有效。受控反事实没有在线反馈，条件最优不代表全局最优。五模型小样本不能证明等效。

## 读取与复现

路径相对项目根。宿主机载入正式 env 后，按 [执行记录](provenance/systemd-units.csv) 及 provenance/commands 中的真实参数检查。正式入口为 analysis.phase3d_run、analysis.phase3d_latency、analysis.phase3d_counterfactual、analysis.phase3d_oracle。指标与图使用对应 metrics、statistics、summary 及 figures 模块。请在隔离副本验证，保留原封存不动。Manager 独立复核代码保存在 provenance/audit-sources.json。

文本为 UTF-8。CSV 内嵌的行动、路径和批次用 JSON 解码，大行读取可将 csv.field_size_limit 调至 16 MiB。science.json 的 chunks 按场景/重复/方法索引。各 JSON 封存件用 analysis.run_v2_milestone3_realistic.read_sealed 读取，普通协议由 protocol.sha256 直接验签。PT 权重以 torch.load(..., map_location='cpu', weights_only=True) 读取。counterfactual/cf1 与 cf2 的逐帧 .json.gz 先解 gzip 再核 checksum。oracle 下的同帧 JSON 另列 .exact 批次收据，30 位字符串按站号再用户编号展平原 b 位，必须结合本地和强制掩码解释。站内名额固定时按各站用户组合字典序的笛卡尔积，等分取最早严格最小，近似平局另按 1e-12 判断。

## 工单与实际文件

| Job ID | 授权文件 | 前单 | 审核与合并 |
|---|---|---|---|
| 92df26bc03fe4b80bdb23849184dec35 | analysis/phase3d_inputs.py | — | PASS，已合并 |
| 6f93af555ba14c1c86260548a5c6f979 | analysis/phase3d_teacher.py | — | PASS，已合并 |
| 2b1a933983aa44c2818009da9d9f23aa | analysis/phase3d_policy.py | — | PASS，已合并 |
| d640524c695a4bab88d8cd3c793728f9 | analysis/phase3d_verify.py | — | PASS，已合并 |
| 4b9c3073b4c04121ab529792486e46dd | analysis/phase3d_run.py | — | PASS，已合并 |
| e9e534ceeb6d4cd0ad1e16ac9d13ea51 | analysis/phase3d_states.py | — | PASS，已合并 |
| 984baff471554f98b8598304c80ac10e | analysis/phase3d_replay.py | — | PASS，已合并 |
| c39b53ee837446b5872f266b05b36d86 | analysis/phase3d_rank.py | — | PASS，已合并 |
| 7a2a71a3cdd54a38970432a3b3b73452 | tests/test_phase3d_teacher.py | — | PASS，已合并 |
| 3f67aee4b0e74dffaeaf73eb88d08fc4 | analysis/phase3d_exposure.py | — | PASS，已合并 |
| 4ad5d12b0f3e40deaa9f1f03aaceea49 | analysis/phase3d_metrics.py | — | PASS，已合并 |
| d4d02dd47d6f43f3bf90f3493369a48a | analysis/phase3d_statistics.py | — | PASS，已合并 |
| 00e52d08adb544dbb6105c9d47b004fc | tests/test_phase3d_statistics.py | — | PASS，已合并 |
| 1834fa4f160d4c92932d68d978a9e2c4 | analysis/phase3d_counterfactual.py | — | PASS，已合并 |
| 15798eef669f4bf78ec57392c92e45f7 | analysis/phase3d_oracle.py | — | FAIL，未合并 |
| 812bef93425542049e744bffb72b8376 | analysis/phase3d_latency.py | — | PASS，已合并 |
| 5950059756694d7eb21fd209dfa38f6b | analysis/phase3d_summary.py | — | FAIL，未合并 |
| 5545f4222e6b49a790653dce2c6dff58 | tests/test_phase3d_rank.py | — | PASS，已合并 |
| c3c41a21004844bdb5bdf9fafbd65b33 | tests/test_phase3d_policy.py | — | PASS，已合并 |
| 3f344e6d522b4413b170c8d67388cae1 | tests/test_phase3d_replay.py | — | PASS，已合并 |
| 993ab80de0034c86927bd7b57bb5bb76 | analysis/phase3d_figures_teacher.py | — | PASS，已合并 |
| cc75bc4c6b794650b2e13ac13e0f9f8b | analysis/phase3d_figures_system.py | — | PASS，已合并 |
| 2c385f97f99d4f85ab8defff30f1f378 | analysis/phase3d_figures_dynamic.py | — | PASS，已合并 |
| 8c76a9a4152341c2b99e7f87b300ecc5 | analysis/phase3d_figures_cf.py | — | PASS，已合并 |
| b9e011241b364e8f8209c6ed1eac612c | tests/test_phase3d_inputs.py | — | PASS，已合并 |
| dcc3ba73bc8743f482057040a0f03f3d | analysis/phase3d_oracle.py | 15798eef669f4bf78ec57392c92e45f7 | PASS，已合并 |
| 5ba4c4a8ad134c4ea157c635044cc487 | analysis/phase3d_summary.py | 5950059756694d7eb21fd209dfa38f6b | PASS，已合并 |
| 9200bca56a754acf93fd13a23051d6b7 | analysis/phase3d_verify.py | d640524c | PASS，已合并 |
