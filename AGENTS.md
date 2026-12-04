# Project Instructions

## Host GPU and sandbox visibility

- The host machine has an NVIDIA GeForce RTX 4090 reserved for formal experiments.
- Formal runs are pinned to GPU UUID
  `GPU-9bd37703-4d1f-1565-6e12-6630229223e5`, as configured in
  `systemd/formal-gpu.env`.
- The Codex sandbox may be unable to access the NVIDIA device nodes, NVIDIA
  driver, `nvidia-smi`, or the host user-level systemd bus. A GPU or systemd
  visibility failure inside the sandbox is a sandbox limitation and, by
  itself, is not evidence that the host GPU or formal service is unavailable.
- Do not silently replace a requested formal GPU run with a CPU run. Formal
  experiments must still be launched in the host execution context and pass
  `scripts/formal_gpu_gate` there.

## Mathematical content preview

- 当回答包含较多数学公式、推导、矩阵、分段函数或其他在终端中不易阅读的数学内容时，将完整且排版良好的版本写入 `.codex/codex_preview.md`。
- 始终复用并覆盖 `.codex/codex_preview.md`，不要为每次回答创建新的临时 Markdown 文件。
- 预览文件使用标准 Markdown 与 LaTeX：行内公式使用 `$...$`，独立公式使用 `$$...$$`。
- 此类回答在终端中只保留主要结论，并说明详细公式已写入 `.codex/codex_preview.md`。
- 只有用户明确要求“保存这次分析”“整理成正式文档”或表达同等意图时，才创建新的长期保存文件。
- 不要将 `.codex/codex_preview.md` 加入 Git 提交。

## 本项目的事件驱动 Agent 工作流

- 用户与当前 Codex Manager 对话。Manager 分析需求、拆分任务、限定读写范围、派单和独立 Review。Worker 负责执行授权的实现或验证，报告实际改动、命令、结果及失败证据。
- 项目根为 `/home/hp/projects/LDA/Undergraduate-Thesis-Research-Record`。从这里使用本机共享 v2 入口，完整工单经标准输入传入。

  ```bash
  agent_v2=(/home/hp/projects/myproject/agent_workflow/bin/agent-v2 --config "$HOME/.local/share/agent-workflow-v2/config.json")
  project=$(pwd -P)
  manager=${CODEX_SESSION_ID:?需要已登记的 Manager 会话 ID}
  "${agent_v2[@]}" submit "$project" --scope "$authorized_path" < "$order_file"
  "${agent_v2[@]}" status "$job_id"
  "${agent_v2[@]}" inbox --manager-id "$manager"
  "${agent_v2[@]}" review "$job_id" "$verdict" --manager-id "$manager" --reason "$reason"
  "${agent_v2[@]}" merge "$job_id" --manager-id "$manager"
  "${agent_v2[@]}" route status "$project"
  v1_archive_bus=/home/hp/.local/share/lda-workflow-v1-P4lEL0R8/bus
  "${agent_v2[@]}" archive-inspect --root "$v1_archive_bus"
  ```

- 沿用发起对话的 Session 和 Thread，在工单中记录两者。每个授权路径单独传入 `--scope`，按项目路由选档。须严格空写范围的验收由 Manager 只读执行，复算哈希并检查写范围。
- 派单后报告 Job ID，通过审核收件箱接收结果。Manager 核对项目真实路径、Job、会话身份、用量和 Worker 结果，对照派单前工作区检查真实 diff 和未跟踪文件，独立运行相关测试，再登记 PASS 或 FAIL。验收 PASS 且已有合并授权时执行 `merge`。错误和失败证据应保留并报告。
- 共享入口见 [v2 运维说明](/home/hp/projects/myproject/agent_workflow/README_v2.md)。本项目旧记录用 `archive-inspect --root "$v1_archive_bus"` 查询。
