# Phase 3B 独立验收

**工程验收通过。** 预注册三项主要比较只有 P1 通过 Holm 校正。保留现有旗舰，不自动进入 Phase 3C。早期 preflight.md 仅记录授权之前的历史状态，最终状态以本文件和 [verification.json](verification.json) 为准。

## 身份、隔离与回退

Manager 的 Session 和 Thread 均为 01a26813-7f54-7700-97ff-e3be743ab32d。起初共享配置缺少本会话，首次 FAIL 登记被拒绝。经本轮单独授权，仅临时登记本会话。备份、恢复及逐字节比较均通过，恢复后 SHA-256 为 8725d6479a5435c8bcf60c0eb352137f5c44c85aac9e01bf1f3ac2408b98c3c7。全部 28 单由共享 v2 的 Codex 路由执行，未派往 DSH。21 次通过并项目内合并，涉及 18 个新增文件。7 次 FAIL 均有同链后继。未提交、推送或改生产策略。

逐单查阅审核收件箱、独立副本、Worker 报告、实际 diff、路径范围和用量。逐份重构新增文件并复算摘要，对 3 次后处理更新从保留的上一版本重放补丁并核对最终字节。详见 [工单读回](provenance/jobs-readback.csv)、[最终源文件哈希](provenance/reviewed-files-final.json) 和每个工单目录。Worker 有记录的输入总量 14,696,809 tokens，其中缓存输入 13,429,888，输出 282,560。缓存写入量和总费用未知。

241 份原始受保护文件与 2,951 个历史归档文件 SHA-256 复算一致。原工作区 46 项状态保留，已暂存与未暂存的差异摘要均未变。与运行前相比仅新增授权分析及测试文件，结果另置独立目录。[运行命令和退出状态](provenance/commands.csv) 对应 logs 下各单元同名 metadata.txt，时间按主机时区记录。

## 独立核查

- 既有回归 176 项通过，新增模型 10、策略 6、统计 6、训练 3、回放 5 项均通过。另对 5,120 组小规模名额分配穷举对拍，验证稳定裁剪、强制路由、置换与原模型输出。旧方法开发输入等价和未来扰动测试通过。
- 复核 Phase 3A 三份固定身份、480 条历史轨迹、233 个引用产物和 5 份 M2 权重。按旧任务物理清算独立重建 40,960 帧教师特征及标签，逐帧哈希一致。核对训练、验证分割和新旧输入交集。八场景共享扰动对齐，每个环境 512 帧，输入审计见 [input_audit.csv](input_audit.csv)。
- 逐轮核对 150 行训练史与 checkpoint 证据，复算最早最小交叉熵轮次、初始化权重、五份最终头、原主干哈希。正式闭环仅原主干参与在线更新。核对相同环境下初始状态和输入、全部头绑定、首末哈希、按帧的参数链、每次采样 64 个不同已提交帧与 corrected 标签数。
- 560 条共 286,720 帧，每帧 16 个不同完整动作。独立按离散边际代价全排序重建名额和首轮 mask，核查每个提交动作均达到已评价最小值。按实际提交后的物理队列、虚拟队列和时延重新计算二次漂移，最大绝对差 1.42×10⁻¹⁴，硬违约零。没有把所有未提交候选的资源解逐一重新求解。见 [逐轨迹核对](provenance/trajectory-check.csv)。
- 按到达帧、精确完成事件和独立窗口截止复算 6,720 个窗口及 20,160 个分站组合。完成率与完成、删失 P95/P99 一致，三个主指标绝对差不超过 5.69×10⁻¹⁴。另从环境原值复算 140,007 行汇总、420,021 行配对和 60,003 行效应，核对标准差、t 区间、逐种子差、主比较 p 和 Holm 校正。[统计核对](provenance/stat-reconciliation.json) 覆盖 177 个数值指标。
- [反事实核对](provenance/paired-replay-check.csv) 覆盖预注册的 5,120 对，正式母分支路径、评价数、得分和动作一致。离线两分支不回写。另复核 40,960 个新教师样本的分类和路由、两类混淆表及 [40,960 帧漂移](provenance/drift-check.csv)。
- 独占串行计时一次通过，21 个正式前缀逐一比较 96 帧，0 次争用退回。独立复算 672 个计时帧和各组件汇总。14 对 PDF 和 300 dpi PNG 通过图表数据、可读性和标签检查，参见 [预览](provenance/figures-preview-final.jpg) 和 [图表复核](provenance/figure-audit-v2.json)。

## 失败、修复及证据保留

1. 最初我在训练器派单中没有写清每个模型都用同一完整分割。首版只抽取每模型一对环境。独立测试暴露十个失败子例后，按 r=0…6 与 r=7…9 修正。训练前复验全部 40,960 行、拒绝分割重叠。正式训练和闭环各一次完成。
2. 早期教师重建以总积压近似旧任务时间，独立特征有 14,060 处差异。改按实际清算后完全一致。早期统计复算误读空字段、输入测试误判合法共享、回放入口与测试开发身份不一致以及回放测试遗漏多尺度边界，均保留原记录。修正了预测与回放的权重身份、候选去重计数和绘图字段。历史输入正例、混合身份、路径和评分篡改负例通过。
3. 全量后处理发现预测入口另有集合内全唯一假设，改为严格校验同 r、同帧、同名义均值和相同实际工作量，其他碰撞全部拒绝。最初负例试图改只读数组，改用独立副本复测六项。预测全量重跑成功。漂移入口错误导入 get_input_vector，改取教师同一来源，复算通过。森林图图注重叠，调整边距后重新生成。初版文件和图保存在 provenance 下。字体 semibold 使用本机 700 字重回退。
4. 后处理三项修订均经新工单复核合并，不涉及冻结的 186 份运行源码及配置，protocol.json、训练和闭环证据未改。最终验收首次按通配符误取独立主比较日志，改为按真实 unit 精确定位逐帧复核日志。所有失败保留在 logs、provenance 和原始 v2 工单。

## 逐单索引

|Job ID|写范围|审核结果|父单|
|---|---|---|---|
|[e58236daecfa41c29b7ae5f6956e9d50](provenance/e58236daecfa41c29b7ae5f6956e9d50/changes.diff)|analysis/phase3b_teacher.py|MERGED|—|
|[01225208e5074df7a9f88ef78ad7544a](provenance/01225208e5074df7a9f88ef78ad7544a/changes.diff)|analysis/phase3b_inputs.py|MERGED|—|
|[e2af74914129494aa4a7b08e56083412](provenance/e2af74914129494aa4a7b08e56083412/changes.diff)|analysis/phase3b_model.py|MERGED|—|
|[06f870a7f8d442df81d8b8999e8c725d](provenance/06f870a7f8d442df81d8b8999e8c725d/changes.diff)|analysis/phase3b_train.py|FAIL|—|
|[c979f77879a0451f943bad234a401a35](provenance/c979f77879a0451f943bad234a401a35/changes.diff)|tests/test_phase3b_model.py|MERGED|—|
|[7cfa460e18474634a535f85614395b60](provenance/7cfa460e18474634a535f85614395b60/changes.diff)|analysis/phase3b_policy.py|MERGED|—|
|[7434c63d9f6a45beaea6a4f412a81102](provenance/7434c63d9f6a45beaea6a4f412a81102/changes.diff)|analysis/phase3b_run.py|MERGED|—|
|[464d4bf79d674477be86574d69e61cb2](provenance/464d4bf79d674477be86574d69e61cb2/changes.diff)|tests/test_phase3b_policy.py|MERGED|—|
|[239525b56a1a4a38a2601f69d38ff87b](provenance/239525b56a1a4a38a2601f69d38ff87b/changes.diff)|analysis/phase3b_statistics.py|MERGED|—|
|[48f3e5d274f74a5db29a43bd40de1485](provenance/48f3e5d274f74a5db29a43bd40de1485/changes.diff)|tests/test_phase3b_statistics.py|MERGED|—|
|[7f49660000174d1ca5d3c6c00a7dcd0f](provenance/7f49660000174d1ca5d3c6c00a7dcd0f/changes.diff)|analysis/phase3b_replay.py|FAIL|—|
|[8866023eceb84c4db96d028cf374105b](provenance/8866023eceb84c4db96d028cf374105b/changes.diff)|analysis/phase3b_metrics.py|FAIL|—|
|[31ce3255dd8442ccaa193579724ce127](provenance/31ce3255dd8442ccaa193579724ce127/changes.diff)|analysis/phase3b_prediction.py|FAIL|—|
|[feb3a3b496b74cbca15ad2b3cef3c6b3](provenance/feb3a3b496b74cbca15ad2b3cef3c6b3/changes.diff)|analysis/phase3b_latency.py|MERGED|—|
|[9b2805d3f41f44bb8744a1e2af312bfd](provenance/9b2805d3f41f44bb8744a1e2af312bfd/changes.diff)|analysis/phase3b_drift.py|MERGED|—|
|[ed638a442c1241c892d4fa287e2c2511](provenance/ed638a442c1241c892d4fa287e2c2511/changes.diff)|tests/test_phase3b_replay.py|FAIL|—|
|[1c26d4d797db4930b8bf4f4323c76bf9](provenance/1c26d4d797db4930b8bf4f4323c76bf9/changes.diff)|analysis/phase3b_figures.py|FAIL|—|
|[04f13e20399046a0b66fbe803c41068a](provenance/04f13e20399046a0b66fbe803c41068a/changes.diff)|tests/test_phase3b_training.py|MERGED|—|
|[136a403a14c34d8ab60c22a40d4d3b25](provenance/136a403a14c34d8ab60c22a40d4d3b25/changes.diff)|analysis/phase3b_train.py|MERGED|06f870a7f8d442df81d8b8999e8c725d|
|[f911c591f7404565af6fb7b82357acab](provenance/f911c591f7404565af6fb7b82357acab/changes.diff)|analysis/phase3b_replay.py|MERGED|7f49660000174d1ca5d3c6c00a7dcd0f|
|[fad60b59386d4373a9e90c4f58f0446c](provenance/fad60b59386d4373a9e90c4f58f0446c/changes.diff)|tests/test_phase3b_replay.py|FAIL|ed638a442c1241c892d4fa287e2c2511|
|[7533478632aa4e68b83179bb618d5c39](provenance/7533478632aa4e68b83179bb618d5c39/changes.diff)|analysis/phase3b_prediction.py|MERGED|31ce3255dd8442ccaa193579724ce127|
|[241019ad8221413fbdf13abb02c967ac](provenance/241019ad8221413fbdf13abb02c967ac/changes.diff)|analysis/phase3b_metrics.py|MERGED|8866023eceb84c4db96d028cf374105b|
|[cd6829f515194d13a71edd6282632d2c](provenance/cd6829f515194d13a71edd6282632d2c/changes.diff)|analysis/phase3b_figures.py|MERGED|1c26d4d797db4930b8bf4f4323c76bf9|
|[503f0e970d6e4c358ddfd2e2d7151f5a](provenance/503f0e970d6e4c358ddfd2e2d7151f5a/changes.diff)|tests/test_phase3b_replay.py|MERGED|fad60b59386d4373a9e90c4f58f0446c|
|[d81670188fb2421db0c98af190fab9ce](provenance/d81670188fb2421db0c98af190fab9ce/changes.diff)|analysis/phase3b_prediction.py|MERGED|—|
|[5aa83a5cc51c408aa93353bc1b46bd43](provenance/5aa83a5cc51c408aa93353bc1b46bd43/changes.diff)|analysis/phase3b_drift.py|MERGED|—|
|[bb234411a5a14c5499be0126e3bb043d](provenance/bb234411a5a14c5499be0126e3bb043d/changes.diff)|analysis/phase3b_figures.py|MERGED|—|
