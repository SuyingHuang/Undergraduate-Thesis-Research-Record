# 文档导航

> **任何本地或新接手 Agent 必先阅读此全局成果总账。** [最新成果、数据与引用口径](RESULTS_MASTER_20261209.md)

本页是研究仓库的文档总入口。历史脚本和报告继续保留以保证复现，但新实验应从
“当前规范”开始，不应从日期最早或文件名最像入口的脚本猜测用法。

## 当前规范

| 文档 | 用途 | 状态 |
| --- | --- | --- |
| [`../README.md`](../README.md) | 项目概览、算法和工程边界 | 当前 |
| [`METRIC_DEFINITION.md`](METRIC_DEFINITION.md) | 时延惩罚的精确定义与论文推荐表述 | 当前，正式实验口径 |
| [`EXPERIMENT_GUIDE.md`](EXPERIMENT_GUIDE.md) | 测试、标定、pilot、正式 sweep、后台状态 | 当前，运行入口 |
| [`CALIBRATION_20260913.md`](archive/CALIBRATION_20260913.md) | 当前目标参考尺度的命令、样本和结果 | 当前，正式实验依据 |
| [`FORMAL_READINESS_20260913.md`](archive/FORMAL_READINESS_20260913.md) | 测试、smoke、pilot 与正式启动判断 | 历史记录（2026-09-13 GPU 0 故障，已通过单卡 UUID 门禁隔离解除阻塞） |
| [`../PROJECT_REVIEW_AND_ROADMAP.md`](../PROJECT_REVIEW_AND_ROADMAP.md) | 项目审计、证据边界和后续路线 | 当前 |
| [`HANDOFF_20261203.md`](archive/HANDOFF_20261203.md) | 研究目标、冻结基线、实验进度和验收清单 | 历史快照（2026-12-03 交接） |
| [`old_bs_cross_frame_theory.md`](old_bs_cross_frame_theory.md) | 旧 BS 任务跨帧调度的理论边界 | 当前参考 |

## 最新正式基线（Path B 物理无量纲归一化 · 2026-12）

- Path B 正式提交链包含 M1 Step 1 `64aaa3b`、M1 Step 2 `deffad4`、M2 `140ba9a`、M3 `2d7d015`、导师三项补实验 `4fec24d` 与历史文档归档 `11b20cf`。
- 正式实验固定使用单张 RTX 4090，设备 UUID 为 `GPU-9bd37703-4d1f-1565-6e12-6630229223e5`。

| 阶段 | 运行入口 | 五种子正式报告 |
| --- | --- | --- |
| M1 Step 1 · V 帕累托摸底 | [`analysis/run_v2_physical_v_sweep.py`](../analysis/run_v2_physical_v_sweep.py) | [报告目录](../results/v2_physical_scaling_20261205/step1_v_pareto_sweep_5seed/) · [report.md](../results/v2_physical_scaling_20261205/step1_v_pareto_sweep_5seed/report.md) |
| M1 Step 2 · 统一基准与帕累托消融 | [`analysis/run_v2_physical_step2_benchmark.py`](../analysis/run_v2_physical_step2_benchmark.py) | [报告目录](../results/v2_physical_scaling_20261205/step2_unified_and_pareto_5seed/) · [report.md](../results/v2_physical_scaling_20261205/step2_unified_and_pareto_5seed/report.md) |
| M2 · 算法升级与公平消融 | [`analysis/run_v2_milestone2_upgrade.py`](../analysis/run_v2_milestone2_upgrade.py) | [report.md](../results/v2_physical_scaling_20261205/milestone2_algo_upgrade_5seed/report.md) |
| M3 · 非对称、潮汐与 RF 泛化 | [`analysis/run_v2_milestone3_realistic.py`](../analysis/run_v2_milestone3_realistic.py) | [report.md](../results/v2_physical_scaling_20261205/milestone3_realistic_5seed/report.md) |
| 导师反馈 · 三项最小补实验 | [`analysis/run_v2_advisor_followup.py`](../analysis/run_v2_advisor_followup.py) | [report.md](../results/v2_physical_scaling_20261205/advisor_followup_minimal_5seed/report.md) |

## 实验记录

`analysis/` 下的文档分为三类：

- `*_preregistration.md`：运行前冻结的设计、种子和停止规则；
- `20*_results.md`：已经完成的阶段结果和结论边界；
- `20*_pause.md`、`*_status.md`、`*_summary.md`：过程记录或阶段性汇总；
- 故障与阻塞事件单独记录，例如
  [`../analysis/20260913_gpu_hardware_fault.md`](../analysis/archive_202609/20260913_gpu_hardware_fault.md)。

当前正式主线使用 `coupled + legacy`。`budgeted-75%` 只作为机制基线；
`joint_dpp` 及 witness 路线已按预注册规则终止。要复现实验历史时再直接使用
`analysis/run_*.py`，不要把这些入口当作新一轮正式 sweep 的默认入口。

## 唯一推荐工程入口

```bash
scripts/ldactl help
```

该入口统一转发测试、smoke、标定、数值 oracle、前台 sweep 和后台正式实验控制；
原脚本继续保留，因此既有命令和历史 manifest 不受影响。

## 节 A · P0 正式审计补录

以总账节 A 为准，查询 S3 单星共享、S1/S2 统一完成容差及原生 LDA 等预算完全交叉。过境窗、精确任务时延与右删失下界、历史宽搜与等预算版本均按各自口径列示。[全局成果总账](RESULTS_MASTER_20261209.md#节-a--p0-物理与统计修复补录) · [P0 审计报告](../results/v2_physical_scaling_20261205/p0_audit_fixes_5seed/report.md)

## 节 B · Phase 1–3D 收官与分支导航

保留现有默认旗舰，停止扩展 Phase 3E。需求门控、分站名额、表示漂移与教师站序公平性的结论见总账节 B。[扩展机制探索结论](RESULTS_MASTER_20261209.md#节-b--phase-13d-扩展机制探索结论)

| 分支 | 内容 |
| --- | --- |
| [`codex/linux-server`](https://github.com/SuyingHuang/Undergraduate-Thesis-Research-Record/tree/codex/linux-server) | 正式主线，包含 P0 修复、轻量审计表及最新全局成果总账 |
| [`codex/cpp-accel-prototype`](https://github.com/SuyingHuang/Undergraduate-Thesis-Research-Record/tree/codex/cpp-accel-prototype) | C++ 部署加速原型及其验证报告 |
| [`codex/phase1-3d-exploration`](https://github.com/SuyingHuang/Undergraduate-Thesis-Research-Record/tree/codex/phase1-3d-exploration) | Phase 1–3D 探索代码、测试与各阶段报告和独立审核 |
