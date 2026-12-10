# Path B 导师反馈三项补实验

五个环境种子为 42、123、456、789、1000，均用 V=0.3。95% 区间按种子配对的均值作 Student t 区间。离线逐帧对比先在各种子内取均值，胜平负使用 1e−12 分差容差。下表的分数差为左减右，负值利于左侧。

正式运行至发布历时 909.6 秒。闭环服务 499.1 秒，离线服务 391.0 秒。二者可以重叠。闭环和离线正式服务各自通过指定 RTX 4090 门禁，零物理硬越界、零兜底、零外生失配。

## 实验 1 · 固定母动作的搜索

每种子每场景等距选帧 0、8、…、504，另覆盖全部历史交换胜出帧。初始没有合法跨站交换时，纯交换臂提前停机。全样本结果保留这种行为，严格等预算行仅纳入三臂均实评 16 个唯一动作的帧。达到同目标的动作数按首次达到阈值的完整求解批次计。共同可达目标取三臂最终分的最大值，最佳目标取最小值。

| 场景 | 均匀样本三臂均满预算 | 历史交换胜出样本 | 单翻阶段无改善 | 单翻终点邻域查尽 |
| --- | --- | --- | --- | --- |
| legacy | 311/320 | 674 | 105 | 0 |
| S1 | 286/320 | 1118 | 125 | 0 |
| S2 | 282/320 | 1126 | 151 | 0 |

| 场景 | 分组 | 配对 | 均值 [95% CI] | 中位 / P95 | 帧胜/平/负 |
| --- | --- | --- | --- | --- | --- |
| legacy | sampled64_all_b16 | hybrid_flip_swap - flip_only | -0.00290683 [-0.00659944, 0.00078579] | 0 / 0.00362221 | 59/182/70 |
| legacy | sampled64_all_b16 | swap_only - flip_only | 0.00767368 [0.00381028, 0.0115371] | 1.78088e-05 / 0.0726934 | 72/81/158 |
| legacy | sampled64_all_b16 | hybrid_flip_swap - swap_only | -0.0105805 [-0.0133361, -0.0078249] | 0 / 0.000477062 | 148/133/30 |
| legacy | historical_swap_win_all_b16 | hybrid_flip_swap - flip_only | -0.00865704 [-0.0129455, -0.00436855] | -0.00163337 / 0.00179614 | 512/88/74 |
| legacy | historical_swap_win_all_b16 | swap_only - flip_only | -0.00906929 [-0.0130462, -0.00509237] | -0.0018703 / 0.00659096 | 533/62/79 |
| legacy | historical_swap_win_all_b16 | hybrid_flip_swap - swap_only | 0.000412244 [-0.000494631, 0.00131912] | 0 / 0.00655531 | 23/465/186 |
| S1 | sampled64_all_b16 | hybrid_flip_swap - flip_only | -0.0150634 [-0.017676, -0.0124509] | 0 / 0.00843989 | 134/124/28 |
| S1 | sampled64_all_b16 | swap_only - flip_only | -0.0259658 [-0.0374208, -0.0145108] | -0.0037829 / 0.0540283 | 154/77/55 |
| S1 | sampled64_all_b16 | hybrid_flip_swap - swap_only | 0.0109024 [0.00133628, 0.0204684] | 0 / 0.106874 | 45/130/111 |
| S1 | historical_swap_win_all_b16 | hybrid_flip_swap - flip_only | -0.0360867 [-0.0386173, -0.033556] | -0.030706 / 0.00670406 | 1029/11/78 |
| S1 | historical_swap_win_all_b16 | swap_only - flip_only | -0.0611344 [-0.076648, -0.0456209] | -0.0468367 / 0.00573732 | 1041/7/70 |
| S1 | historical_swap_win_all_b16 | hybrid_flip_swap - swap_only | 0.0250478 [0.0118585, 0.038237] | 0.00501605 / 0.109075 | 22/376/720 |
| S2 | sampled64_all_b16 | hybrid_flip_swap - flip_only | -0.0142135 [-0.0176599, -0.0107671] | 0 / 0.0151641 | 120/129/33 |
| S2 | sampled64_all_b16 | swap_only - flip_only | -0.0172849 [-0.0257806, -0.00878927] | 0 / 0.0547585 | 136/87/59 |
| S2 | sampled64_all_b16 | hybrid_flip_swap - swap_only | 0.00307142 [-0.0025775, 0.00872033] | 0 / 0.0562226 | 46/151/85 |
| S2 | historical_swap_win_all_b16 | hybrid_flip_swap - flip_only | -0.0274798 [-0.0306725, -0.024287] | -0.0206212 / 0.0227955 | 930/78/118 |
| S2 | historical_swap_win_all_b16 | swap_only - flip_only | -0.0400138 [-0.0489288, -0.0310989] | -0.0292317 / 0.0195945 | 954/63/109 |
| S2 | historical_swap_win_all_b16 | hybrid_flip_swap - swap_only | 0.0125341 [0.00598082, 0.0190874] | 0.00128931 / 0.0728661 | 37/448/641 |

[全样本、历史子集和单翻停滞](exp1_swap_summary.csv) · [同分动作数](exp1_swap_targets.csv) · [逐帧与原始来源](exp1_swap_frames.csv)

## 实验 2A · 固定掩码的连续优化

空队列阈值为 BS 总积压 ≤1 bit，截断帧按最小站点截断距离取样，热点优先选卫星能耗绑定帧。每类 25 帧。SLSQP 使用生产 KKT、缩小分配以及向任务完成边界扰动三起点。接受前的无量纲约束正残差至多 1e−9，最终以物理量零超限检查。已找到的可行改善是 KKT 最优性差距的下界，放松共享容量与 BS 新任务能耗得到逐帧上界。表中分位数来自样本，数值优化提供局部候选。

| 状态 | 已找到改善均值 [95% CI] | 改善中位 / P95 / 最大 | 松弛上界中位 / 最大 | 收敛且可行起点 |
| --- | --- | --- | --- | --- |
| empty_Q_BS | 0.0837486 [0.056465, 0.111032] | 0.047136 / 0.363575 / 0.407788 | 0.454962 / 0.822268 | 75/75 |
| hotspot_or_binding | 0.165522 [0.0301946, 0.300849] | 0.0880842 / 0.502092 / 0.575957 | 1.39253 / 1.85283 | 67/75 |
| near_energy_clip | 0.117794 [0.0323957, 0.203192] | 0.0848433 / 0.197862 / 0.780165 | 0.571439 / 1.68288 | 75/75 |

[相对改善及频率变化](exp2a_lower_summary.csv) · [逐帧与原始来源](exp2a_lower_frames.csv)

## 实验 2B · 旧任务清算 2×2

沿用原生 LDA 宽搜与连续 KKT，四格统一 sequential TCOPQ、三轮坐标搜索、相同冷启动种子，关闭 COB/MTD 候选和评分。在同一清算列内只切上层评分。下表收益为线性减精确，括号外比例为 75% 清算收益除以满频收益。负保留率表示收益反向。

| 窗口 | 指标 | 满频收益 | 75% 清算收益 | 保留率 | 收益差 [95% CI] |
| --- | --- | --- | --- | --- | --- |
| full256 | delay_s | 1.63127 | 0.298061 | 18.3% | -1.33321 [-1.70281, -0.96361] |
| full256 | backlog_mbit | 66.1195 | 23.9223 | 36.2% | -42.1971 [-54.4266, -29.9677] |
| full256 | bs_energy_j | 96.748 | 67.8111 | 70.1% | -28.9369 [-59.5859, 1.71209] |
| second_half | delay_s | 1.68629 | 0.301865 | 17.9% | -1.38443 [-1.81734, -0.951508] |
| second_half | backlog_mbit | 67.393 | 24.1551 | 35.8% | -43.2379 [-57.0956, -29.3802] |
| second_half | bs_energy_j | 98.6101 | 68.634 | 69.6% | -29.976 [-63.2652, 3.31314] |

[完整四格均值及区间](exp2b_clearing_summary.csv) · [配对胜场](exp2b_clearing_pairs.csv) · [逐种子与原始来源](exp2b_clearing_seed_pairs.csv)

## 实验 3 · 对称架构与固定人数排序

3A 复用 M2 检查点，LocalEquiv 沿用 M3 的可行集概率和作为人数锚，HierAttn 使用现存预测头。3B 在同一旗舰状态上复算两个架构的冻结和当帧在线权重。在线权重沿自身封存状态和已验证标签重建，逐次检查采样批、损失和 tensor SHA-256。每组固定预测人数，只替换 Phase A 的排序。Phase B 保持同一神经不确定度、站点交错与压力规则。

| 窗口 | 配对 | 指标 | 均值 [95% CI] | 种子胜/平/负 |
| --- | --- | --- | --- | --- |
| full512 | LocalEquiv_hybrid_b16_onlineSD - LocalEquiv_hybrid_b16 | delay_s | -0.336706 [-0.571719, -0.101693] | 5/0/0 |
| full512 | LocalEquiv_hybrid_b16_onlineSD - LocalEquiv_hybrid_b16 | backlog_mbit | -11.8578 [-19.1646, -4.55102] | 5/0/0 |
| full512 | LocalEquiv_hybrid_b16_onlineSD - LocalEquiv_hybrid_b16 | bs_energy_j | -22.5112 [-38.3846, -6.63781] | 5/0/0 |
| full512 | HierAttn_hybrid_b16_onlineSD - HierAttn_hybrid_b16 | delay_s | -0.471883 [-0.725483, -0.218283] | 5/0/0 |
| full512 | HierAttn_hybrid_b16_onlineSD - HierAttn_hybrid_b16 | backlog_mbit | -14.5137 [-22.1909, -6.83655] | 5/0/0 |
| full512 | HierAttn_hybrid_b16_onlineSD - HierAttn_hybrid_b16 | bs_energy_j | -34.2094 [-51.8289, -16.5899] | 5/0/0 |
| full512 | HierAttn_hybrid_b16 - LocalEquiv_hybrid_b16 | delay_s | 0.112768 [-0.314213, 0.539748] | 1/0/4 |
| full512 | HierAttn_hybrid_b16 - LocalEquiv_hybrid_b16 | backlog_mbit | -0.12745 [-13.394, 13.1391] | 4/0/1 |
| full512 | HierAttn_hybrid_b16 - LocalEquiv_hybrid_b16 | bs_energy_j | 16.1222 [-13.29, 45.5344] | 1/0/4 |
| full512 | HierAttn_hybrid_b16_onlineSD - LocalEquiv_hybrid_b16_onlineSD | delay_s | -0.0224098 [-0.141991, 0.0971711] | 3/0/2 |
| full512 | HierAttn_hybrid_b16_onlineSD - LocalEquiv_hybrid_b16_onlineSD | backlog_mbit | -2.78338 [-6.43877, 0.872009] | 4/0/1 |
| full512 | HierAttn_hybrid_b16_onlineSD - LocalEquiv_hybrid_b16_onlineSD | bs_energy_j | 4.42401 [-4.15965, 13.0077] | 1/0/4 |
| second_half | LocalEquiv_hybrid_b16_onlineSD - LocalEquiv_hybrid_b16 | delay_s | -0.583176 [-0.850656, -0.315697] | 5/0/0 |
| second_half | LocalEquiv_hybrid_b16_onlineSD - LocalEquiv_hybrid_b16 | backlog_mbit | -19.9248 [-28.5759, -11.2737] | 5/0/0 |
| second_half | LocalEquiv_hybrid_b16_onlineSD - LocalEquiv_hybrid_b16 | bs_energy_j | -38.4808 [-56.7707, -20.1909] | 5/0/0 |
| second_half | HierAttn_hybrid_b16_onlineSD - HierAttn_hybrid_b16 | delay_s | -0.654633 [-0.837001, -0.472264] | 5/0/0 |
| second_half | HierAttn_hybrid_b16_onlineSD - HierAttn_hybrid_b16 | backlog_mbit | -20.1772 [-25.6241, -14.7304] | 5/0/0 |
| second_half | HierAttn_hybrid_b16_onlineSD - HierAttn_hybrid_b16 | bs_energy_j | -47.5075 [-58.5121, -36.503] | 5/0/0 |
| second_half | HierAttn_hybrid_b16 - LocalEquiv_hybrid_b16 | delay_s | 0.18097 [-0.137355, 0.499294] | 1/0/4 |
| second_half | HierAttn_hybrid_b16 - LocalEquiv_hybrid_b16 | backlog_mbit | 2.00948 [-7.81964, 11.8386] | 2/0/3 |
| second_half | HierAttn_hybrid_b16 - LocalEquiv_hybrid_b16 | bs_energy_j | 20.8788 [-0.821667, 42.5792] | 1/0/4 |
| second_half | HierAttn_hybrid_b16_onlineSD - LocalEquiv_hybrid_b16_onlineSD | delay_s | 0.109514 [-0.0384154, 0.257442] | 1/0/4 |
| second_half | HierAttn_hybrid_b16_onlineSD - LocalEquiv_hybrid_b16_onlineSD | backlog_mbit | 1.75705 [-2.83206, 6.34616] | 2/0/3 |
| second_half | HierAttn_hybrid_b16_onlineSD - LocalEquiv_hybrid_b16_onlineSD | bs_energy_j | 11.852 [1.59358, 22.1104] | 1/0/4 |

| 场景 | 架构 | 权重 | 神经减卫星传输时延排序 [95% CI] | 帧胜/平/负 |
| --- | --- | --- | --- | --- |
| legacy | HierAttn | frozen | -0.0338729 [-0.0409554, -0.0267903] | 212/47/61 |
| legacy | HierAttn | online | -0.0403829 [-0.0467323, -0.0340335] | 236/49/35 |
| legacy | LocalEquiv | frozen | -0.0195967 [-0.0293882, -0.00980533] | 191/49/80 |
| legacy | LocalEquiv | online | -0.0237221 [-0.0364628, -0.0109813] | 190/77/53 |
| S1 | HierAttn | frozen | -0.0133443 [-0.0341459, 0.00745739] | 79/182/59 |
| S1 | HierAttn | online | -0.0873883 [-0.113064, -0.0617122] | 253/30/37 |
| S1 | LocalEquiv | frozen | 0 [0, 0] | 0/320/0 |
| S1 | LocalEquiv | online | -0.0258027 [-0.0535176, 0.00191212] | 112/180/28 |

[3A 逐种子与原始来源](exp3a_architecture_seed_pairs.csv) · [3B 逐帧与原始来源](exp3b_ranking_frames.csv)
