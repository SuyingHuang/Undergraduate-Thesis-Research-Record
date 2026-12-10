# Path B · Physical benchmark · run

Physical objective with Q_ref_phys = 12 Mbit, beta = 1 and baseline V = 0.3. The paired unit is the seed (5 seed(s)). Intervals are pointwise 95% Student-t intervals from seed-level observations where defined.

## Recovered legacy teacher fit

The teacher and weights came from formal attempt `721a0aa60afc4266a5fc3f525304fbc2`.

Collected 1536 independent teacher frames and compared their individual exogenous hashes with 3200 legacy and RF evaluation frames. The seed and frame intersections were empty. The cold LDA_trueDPP teacher used the original legacy preset, its collection pipeline’s interleaved coordinate proposals and fixed delta 0.5. The capture hook recorded the predecision input, committed action and offload mask. The collector performed zero optimizer updates.

The pooled split contained 1344 training frames and 192 held-out frames. Each seed fit used 50 Adam epoch(s) with batch size 64. Selection used pooled validation PR-AUC, then Top-5 precision, then earliest trained epoch.

| Init seed | Held-out teacher | Best epoch | PR-AUC | ROC-AUC | Top-5 precision | Top-5 recall |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | Pooled | 50 | 0.40907 | 0.7454 | 0.40208 | 0.38749 |
| 42 | 7042 | 50 | 0.3405 | 0.70046 | 0.375 | 0.37935 |
| 42 | 7123 | 50 | 0.54282 | 0.83324 | 0.51562 | 0.45551 |
| 42 | 7456 | 50 | 0.30106 | 0.6767 | 0.31563 | 0.3276 |
| 123 | Pooled | 48 | 0.40703 | 0.74524 | 0.39271 | 0.3769 |
| 123 | 7042 | 48 | 0.34229 | 0.70796 | 0.3625 | 0.36529 |
| 123 | 7123 | 48 | 0.53007 | 0.82576 | 0.50625 | 0.44418 |
| 123 | 7456 | 48 | 0.29976 | 0.67829 | 0.30938 | 0.32122 |
| 456 | Pooled | 44 | 0.40802 | 0.74243 | 0.3875 | 0.37351 |
| 456 | 7042 | 44 | 0.33991 | 0.70196 | 0.37188 | 0.37675 |
| 456 | 7123 | 44 | 0.53503 | 0.82107 | 0.48125 | 0.4214 |
| 456 | 7456 | 44 | 0.31189 | 0.68308 | 0.30938 | 0.3224 |
| 789 | Pooled | 49 | 0.41151 | 0.74333 | 0.39062 | 0.37529 |
| 789 | 7042 | 49 | 0.34455 | 0.70235 | 0.35938 | 0.36269 |
| 789 | 7123 | 49 | 0.54792 | 0.82775 | 0.50938 | 0.44887 |
| 789 | 7456 | 49 | 0.30511 | 0.67826 | 0.30312 | 0.31432 |
| 1000 | Pooled | 50 | 0.40551 | 0.74439 | 0.38542 | 0.37186 |
| 1000 | 7042 | 50 | 0.34232 | 0.70509 | 0.35938 | 0.36243 |
| 1000 | 7123 | 50 | 0.531 | 0.82484 | 0.49063 | 0.43702 |
| 1000 | 7456 | 50 | 0.31116 | 0.68355 | 0.30625 | 0.31615 |

## Phase 1 · Closed-loop benchmark at V = 0.3

Revalidated 90 sealed trajectories from formal attempt `e9dd4948acf948798a16df7988e6743b` with their original timing. 25 legacy trajectories matched Step1 over 12800 frames. Both legacy native agents started cold with sequential proposals and the Step1 online schedule. RF replay used the frozen SpaceAgent inputs and pass frames 34–107, inclusive, with native training disabled and the original interleaved native true-DPP proposals. Virtual-energy queues are averaged across the three BSs. Jain uses each BS’s total LEO route count in the window.

### legacy · full512

| Method | Delay penalty (s/task) | Total backlog (Mbit) | BS energy (J/station/frame) | Mean BS virtual-energy queue (J) | Final mean BS virtual-energy queue (J) | LEO route-count Jain index (3 BSs) |
| --- | --- | --- | --- | --- | --- | --- |
| LDA_G1 | 4.6241 [4.5036, 4.7446] | 80.066 [76.103, 84.03] | 176.64 [173.81, 179.48] | 317.09 [277.43, 356.75] | 347.16 [122.88, 571.43] | 0.96686 [0.93585, 0.99786] |
| COB | 4.7844 [4.7673, 4.8014] | 72.948 [72.197, 73.7] | 177.59 [177.07, 178.11] | 264.07 [261.98, 266.16] | 318.5 [185.35, 451.65] | undefined |
| MTD | 3.8297 [3.7565, 3.9028] | 46.802 [44.109, 49.494] | 138.38 [134.96, 141.79] | 175.22 [160.62, 189.82] | 176.09 [78.41, 273.77] | 1 [1, 1] |
| Heuristic_satdelay_topk_b8 | 4.1335 [4.0592, 4.2078] | 57.895 [55.37, 60.419] | 157.16 [153.45, 160.87] | 212.23 [199.55, 224.9] | 221.75 [67.856, 375.65] | 0.99965 [0.99924, 1.0001] |
| C_trueDPP_b16 | 3.6076 [3.5383, 3.6769] | 36.544 [34.03, 39.058] | 122.05 [118.58, 125.52] | 138.6 [128.63, 148.57] | 160.44 [78.537, 242.35] | 0.6032 [0.59578, 0.61062] |
| A_equiv_pooled_topk_b1 | 3.8967 [3.8675, 3.9258] | 41.404 [40.5, 42.309] | 164.23 [161.98, 166.47] | 165.69 [158.92, 172.47] | 149.64 [-35.782, 335.05] | 0.99796 [0.99693, 0.999] |
| A_equiv_pooled_topk_b8 | 3.8181 [3.7258, 3.9105] | 39.494 [36.91, 42.078] | 159.74 [156.29, 163.19] | 157.48 [140.74, 174.23] | 114.69 [33.488, 195.88] | 0.99412 [0.98815, 1.0001] |
| A_equiv_pooled_topk_b16 | 3.648 [3.5208, 3.7751] | 33.756 [29.686, 37.827] | 146.44 [137.25, 155.63] | 129.03 [108.64, 149.42] | 76.333 [-28.273, 180.94] | 0.99427 [0.98702, 1.0015] |
| LDA_trueDPP | 2.9923 [2.7412, 3.2434] | 13.669 [5.584, 21.754] | 80.348 [63.034, 97.663] | 56 [22.241, 89.758] | 35.424 [-12.754, 83.602] | 0.99047 [0.97141, 1.0095] |

| Method A | Method B | Metric | Mean A−B [95% CI] | Wins | Ties | Losses | Undefined |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_equiv_pooled_topk_b16 | C_trueDPP_b16 | delay_penalty_s | 0.04035 [-0.14068, 0.22138] | 2 | 0 | 3 | 0 |
| A_equiv_pooled_topk_b16 | MTD | delay_penalty_s | -0.18172 [-0.36469, 0.0012518] | 4 | 0 | 1 | 0 |
| LDA_trueDPP | LDA_G1 | delay_penalty_s | -1.6318 [-1.8813, -1.3823] | 5 | 0 | 0 | 0 |
| A_equiv_pooled_topk_b16 | C_trueDPP_b16 | mean_backlog_mbit | -2.7875 [-8.9537, 3.3787] | 4 | 0 | 1 | 0 |
| A_equiv_pooled_topk_b16 | MTD | mean_backlog_mbit | -13.045 [-19.228, -6.863] | 5 | 0 | 0 | 0 |
| LDA_trueDPP | LDA_G1 | mean_backlog_mbit | -66.397 [-74.32, -58.475] | 5 | 0 | 0 | 0 |
| A_equiv_pooled_topk_b16 | C_trueDPP_b16 | bs_energy_j_per_bs_frame | 24.388 [13.086, 35.69] | 0 | 0 | 5 | 0 |
| A_equiv_pooled_topk_b16 | MTD | bs_energy_j_per_bs_frame | 8.0612 [-3.6213, 19.744] | 1 | 0 | 4 | 0 |
| LDA_trueDPP | LDA_G1 | bs_energy_j_per_bs_frame | -96.294 [-114.02, -78.567] | 5 | 0 | 0 | 0 |

### rf · pass_window

| Method | Delay penalty (s/task) | Total backlog (Mbit) | BS energy (J/station/frame) | Mean BS virtual-energy queue (J) | Final mean BS virtual-energy queue (J) | LEO route-count Jain index (3 BSs) |
| --- | --- | --- | --- | --- | --- | --- |
| LDA_G1 | 4.6165 [4.3701, 4.8629] | 78.991 [70.915, 87.066] | 174.26 [167.35, 181.16] | 305.51 [243.35, 367.68] | 259.9 [84.442, 435.36] | 0.90858 [0.82638, 0.99078] |
| COB | 4.7644 [4.7006, 4.8282] | 71.902 [69.538, 74.266] | 176.45 [174.56, 178.34] | 257.85 [241.45, 274.24] | 228.54 [156.79, 300.28] | undefined |
| MTD | 3.8894 [3.6564, 4.1225] | 48.313 [39.778, 56.849] | 140.45 [129.23, 151.67] | 177.37 [147.38, 207.36] | 194.91 [-8.269, 398.1] | 1 [1, 1] |
| Heuristic_satdelay_topk_b8 | 4.1315 [4.0087, 4.2543] | 57.068 [51.805, 62.331] | 160.45 [151.67, 169.23] | 206.55 [177.15, 235.96] | 322.88 [123.22, 522.53] | 0.99498 [0.98937, 1.0006] |
| C_trueDPP_b16 | 3.9368 [3.4582, 4.4154] | 45.399 [30.231, 60.566] | 139.76 [110.76, 168.76] | 184.28 [108.86, 259.71] | 126.82 [-21.13, 274.77] | 0.52266 [0.38684, 0.65848] |
| A_equiv_pooled_topk_b1 | 3.9272 [3.7555, 4.099] | 41.877 [36.421, 47.334] | 164.46 [159.4, 169.52] | 169.66 [130.58, 208.73] | 190.84 [109.44, 272.23] | 0.98501 [0.95914, 1.0109] |
| A_equiv_pooled_topk_b8 | 3.8924 [3.7322, 4.0526] | 40.531 [36.152, 44.911] | 159.26 [148.69, 169.83] | 172.37 [137.03, 207.71] | 80.576 [16.564, 144.59] | 0.98102 [0.97008, 0.99195] |
| A_equiv_pooled_topk_b16 | 3.615 [3.3949, 3.8352] | 31.935 [26.094, 37.776] | 142.93 [122.37, 163.49] | 125.25 [90.803, 159.7] | 146.68 [22.548, 270.82] | 0.97237 [0.93511, 1.0096] |
| LDA_trueDPP | 3.1299 [2.7953, 3.4644] | 17.01 [6.0818, 27.938] | 88.364 [61.913, 114.82] | 65.442 [17.598, 113.29] | 127.98 [-59.562, 315.52] | 0.95989 [0.89376, 1.026] |

| Method A | Method B | Metric | Mean A−B [95% CI] | Wins | Ties | Losses | Undefined |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_equiv_pooled_topk_b16 | C_trueDPP_b16 | delay_penalty_s | -0.32178 [-0.98624, 0.34268] | 3 | 0 | 2 | 0 |
| A_equiv_pooled_topk_b16 | MTD | delay_penalty_s | -0.27438 [-0.50323, -0.045528] | 5 | 0 | 0 | 0 |
| LDA_trueDPP | LDA_G1 | delay_penalty_s | -1.4866 [-1.9345, -1.0387] | 5 | 0 | 0 | 0 |
| A_equiv_pooled_topk_b16 | C_trueDPP_b16 | mean_backlog_mbit | -13.464 [-33.316, 6.3878] | 4 | 0 | 1 | 0 |
| A_equiv_pooled_topk_b16 | MTD | mean_backlog_mbit | -16.379 [-24.31, -8.4467] | 5 | 0 | 0 | 0 |
| LDA_trueDPP | LDA_G1 | mean_backlog_mbit | -61.981 [-77.092, -46.869] | 5 | 0 | 0 | 0 |
| A_equiv_pooled_topk_b16 | C_trueDPP_b16 | bs_energy_j_per_bs_frame | 3.1734 [-43.496, 49.843] | 2 | 0 | 3 | 0 |
| A_equiv_pooled_topk_b16 | MTD | bs_energy_j_per_bs_frame | 2.4802 [-13.353, 18.314] | 2 | 0 | 3 | 0 |
| LDA_trueDPP | LDA_G1 | bs_energy_j_per_bs_frame | -85.891 [-112.09, -59.691] | 5 | 0 | 0 | 0 |

## Phase 2 · Serial decision latency

The taskset child used CPU 0 on package 0, core 0, with online siblings [0, 20]. All 9 methods matched their first 32 legacy frames from Phase 1. Affinity, sampled sibling occupancy, and before/after pinned GPU compute PID queries describe the observed conditions. The operating system can still schedule other work on the core. Timing covers synchronized decisions and excludes online training. Each method contributes 32 serial frames at seed 42.

| Method | Mean ms | P95 ms | At most 150 ms | Rate |
| --- | --- | --- | --- | --- |
| LDA_G1 | 709.76 | 754.94 | 0/32 | 0.0% |
| COB | 50.62 | 58.987 | 32/32 | 100.0% |
| MTD | 46.438 | 55.49 | 32/32 | 100.0% |
| Heuristic_satdelay_topk_b8 | 65.922 | 79.461 | 32/32 | 100.0% |
| C_trueDPP_b16 | 293.59 | 312.37 | 0/32 | 0.0% |
| A_equiv_pooled_topk_b1 | 35.135 | 45.319 | 32/32 | 100.0% |
| A_equiv_pooled_topk_b8 | 75.374 | 93.84 | 32/32 | 100.0% |
| A_equiv_pooled_topk_b16 | 131.42 | 166.19 | 27/32 | 84.4% |
| LDA_trueDPP | 640.52 | 678.22 | 0/32 | 0.0% |

## Phase 3 · Legacy V ablation

Sealed 70 fresh b16 chunks across 35 V/seed cases. The 5 V = 0.3 b16 true-DPP reruns matched Phase 1 over 2560 frames. The two b16 variants use the same seed-matched actor, candidate budget and decoder. The seven-method CSVs include the five sealed Step1 baselines. A zero total LEO count leaves Jain undefined. Undefined pairs are counted separately. The tradeoff plots mark the sampled per-method frontiers and the 180 J threshold.

The tables give mean paired differences (A−B) at each V. The [five-metric paired CSV](v_pareto_pair_differences.csv) includes per-seed differences, pointwise intervals, and win, tie, loss and undefined counts for both windows.

### full512

| V | Contrast (A−B) | Delay (s/task) | Backlog (Mbit) | Energy (J/station/frame) | Virtual queue (J) | Jain |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01 | LDA_trueDPP − LDA_G1 | -5.0441 | -178.64 | -80.684 | -766.74 | -0.015086 |
| 0.01 | A_equiv_pooled_topk_b16 − A_equiv_pooled_topk_b16_G1 | -0.64041 | -28.068 | -22.161 | -37.494 | -0.00043705 |
| 0.1 | LDA_trueDPP − LDA_G1 | -2.5338 | -103.75 | -101.31 | -628.46 | 0.066918 |
| 0.1 | A_equiv_pooled_topk_b16 − A_equiv_pooled_topk_b16_G1 | -0.60121 | -24.774 | -30.918 | -60.548 | 0.0052195 |
| 0.3 | LDA_trueDPP − LDA_G1 | -1.6318 | -66.397 | -96.294 | -261.09 | 0.023609 |
| 0.3 | A_equiv_pooled_topk_b16 − A_equiv_pooled_topk_b16_G1 | -0.43447 | -18.184 | -24.941 | -75.001 | 0.0011652 |
| 1 | LDA_trueDPP − LDA_G1 | -0.70037 | -27.233 | -50.491 | -236.78 | 0.056351 |
| 1 | A_equiv_pooled_topk_b16 − A_equiv_pooled_topk_b16_G1 | -0.24679 | -11.36 | -2.5193 | -97.089 | 0.021278 |
| 3 | LDA_trueDPP − LDA_G1 | -0.1832 | -7.7704 | -10.724 | -174.13 | -0.043147 |
| 3 | A_equiv_pooled_topk_b16 − A_equiv_pooled_topk_b16_G1 | -0.064422 | -3.4956 | -0.21449 | -61.002 | -0.002809 |
| 10 | LDA_trueDPP − LDA_G1 | -0.04113 | -1.8113 | -2.8369 | -141.9 | -0.0021951 |
| 10 | A_equiv_pooled_topk_b16 − A_equiv_pooled_topk_b16_G1 | 0.0038296 | -0.31665 | -0.32506 | 4.6943 | 0.0020259 |
| 100 | LDA_trueDPP − LDA_G1 | 0.0089066 | 0.16253 | -0.028584 | 4.1556 | 0.01053 |
| 100 | A_equiv_pooled_topk_b16 − A_equiv_pooled_topk_b16_G1 | -0.0018261 | -0.074671 | -0.57078 | -185.12 | 0.00025817 |

#### Paired differences at V = 0.3

| Method A | Method B | Metric | Mean A−B [95% CI] | Wins | Ties | Losses | Undefined |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LDA_trueDPP | LDA_G1 | delay_penalty_s | -1.6318 [-1.8813, -1.3823] | 5 | 0 | 0 | 0 |
| A_equiv_pooled_topk_b16 | A_equiv_pooled_topk_b16_G1 | delay_penalty_s | -0.43447 [-0.60962, -0.25931] | 5 | 0 | 0 | 0 |
| LDA_trueDPP | LDA_G1 | mean_backlog_mbit | -66.397 [-74.32, -58.475] | 5 | 0 | 0 | 0 |
| A_equiv_pooled_topk_b16 | A_equiv_pooled_topk_b16_G1 | mean_backlog_mbit | -18.184 [-24.603, -11.765] | 5 | 0 | 0 | 0 |
| LDA_trueDPP | LDA_G1 | bs_energy_j_per_bs_frame | -96.294 [-114.02, -78.567] | 5 | 0 | 0 | 0 |
| A_equiv_pooled_topk_b16 | A_equiv_pooled_topk_b16_G1 | bs_energy_j_per_bs_frame | -24.941 [-34.796, -15.085] | 5 | 0 | 0 | 0 |
| LDA_trueDPP | LDA_G1 | bs_virtual_mean_j | -261.09 [-297.98, -224.21] | 5 | 0 | 0 | 0 |
| A_equiv_pooled_topk_b16 | A_equiv_pooled_topk_b16_G1 | bs_virtual_mean_j | -75.001 [-106.33, -43.675] | 5 | 0 | 0 | 0 |
| LDA_trueDPP | LDA_G1 | leo_jain | 0.023609 [0.0044437, 0.042775] | 5 | 0 | 0 | 0 |
| A_equiv_pooled_topk_b16 | A_equiv_pooled_topk_b16_G1 | leo_jain | 0.0011652 [-0.011237, 0.013568] | 3 | 0 | 2 | 0 |

| Method | V with lowest sampled mean delay | Delay (s/task) | Energy (J/station/frame) |
| --- | --- | --- | --- |
| LDA_G1 | 100.0 | 2.8252 | 201.52 |
| LDA_trueDPP | 100.0 | 2.8341 | 201.49 |
| A_equiv_pooled_topk_b16_G1 | 100.0 | 2.7659 | 205.38 |
| A_equiv_pooled_topk_b16 | 100.0 | 2.7641 | 204.81 |

### second_half

| V | Contrast (A−B) | Delay (s/task) | Backlog (Mbit) | Energy (J/station/frame) | Virtual queue (J) | Jain |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01 | LDA_trueDPP − LDA_G1 | -4.7993 | -169.22 | -71.454 | -837.08 | -0.022081 |
| 0.01 | A_equiv_pooled_topk_b16 − A_equiv_pooled_topk_b16_G1 | -0.61479 | -26.677 | -21.077 | -37.057 | -0.0061276 |
| 0.1 | LDA_trueDPP − LDA_G1 | -2.4015 | -99.155 | -102.15 | -905.86 | 0.2145 |
| 0.1 | A_equiv_pooled_topk_b16 − A_equiv_pooled_topk_b16_G1 | -0.70257 | -28.411 | -35.649 | -74.489 | 0.013083 |
| 0.3 | LDA_trueDPP − LDA_G1 | -1.5796 | -64.682 | -92.507 | -261.49 | 0.094627 |
| 0.3 | A_equiv_pooled_topk_b16 − A_equiv_pooled_topk_b16_G1 | -0.43565 | -18.498 | -24.901 | -74.032 | 0.00017822 |
| 1 | LDA_trueDPP − LDA_G1 | -0.44696 | -18.482 | -28.606 | -152.82 | 0.065674 |
| 1 | A_equiv_pooled_topk_b16 − A_equiv_pooled_topk_b16_G1 | -0.21365 | -10.601 | -0.71612 | -84.834 | 0.022164 |
| 3 | LDA_trueDPP − LDA_G1 | -0.047996 | -3.2195 | 0.0070355 | -48.637 | -0.06734 |
| 3 | A_equiv_pooled_topk_b16 − A_equiv_pooled_topk_b16_G1 | -0.064428 | -3.6995 | 0.43327 | -57.573 | 0.013587 |
| 10 | LDA_trueDPP − LDA_G1 | -0.011854 | -0.82222 | 0.37339 | -51.749 | -0.011915 |
| 10 | A_equiv_pooled_topk_b16 − A_equiv_pooled_topk_b16_G1 | -0.0054317 | -0.69631 | -0.23342 | -15.837 | -0.0061198 |
| 100 | LDA_trueDPP − LDA_G1 | 0.021653 | 0.55071 | 1.8241 | 596.87 | -0.038243 |
| 100 | A_equiv_pooled_topk_b16 − A_equiv_pooled_topk_b16_G1 | -0.0019179 | -0.11912 | -0.88218 | -244.61 | 0.00029153 |

#### Paired differences at V = 0.3

| Method A | Method B | Metric | Mean A−B [95% CI] | Wins | Ties | Losses | Undefined |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LDA_trueDPP | LDA_G1 | delay_penalty_s | -1.5796 [-1.8136, -1.3456] | 5 | 0 | 0 | 0 |
| A_equiv_pooled_topk_b16 | A_equiv_pooled_topk_b16_G1 | delay_penalty_s | -0.43565 [-0.62487, -0.24642] | 5 | 0 | 0 | 0 |
| LDA_trueDPP | LDA_G1 | mean_backlog_mbit | -64.682 [-71.723, -57.641] | 5 | 0 | 0 | 0 |
| A_equiv_pooled_topk_b16 | A_equiv_pooled_topk_b16_G1 | mean_backlog_mbit | -18.498 [-25.296, -11.7] | 5 | 0 | 0 | 0 |
| LDA_trueDPP | LDA_G1 | bs_energy_j_per_bs_frame | -92.507 [-106.42, -78.598] | 5 | 0 | 0 | 0 |
| A_equiv_pooled_topk_b16 | A_equiv_pooled_topk_b16_G1 | bs_energy_j_per_bs_frame | -24.901 [-35.36, -14.442] | 5 | 0 | 0 | 0 |
| LDA_trueDPP | LDA_G1 | bs_virtual_mean_j | -261.49 [-280.9, -242.07] | 5 | 0 | 0 | 0 |
| A_equiv_pooled_topk_b16 | A_equiv_pooled_topk_b16_G1 | bs_virtual_mean_j | -74.032 [-107.97, -40.094] | 5 | 0 | 0 | 0 |
| LDA_trueDPP | LDA_G1 | leo_jain | 0.094627 [0.014744, 0.17451] | 5 | 0 | 0 | 0 |
| A_equiv_pooled_topk_b16 | A_equiv_pooled_topk_b16_G1 | leo_jain | 0.00017822 [-0.01398, 0.014336] | 3 | 0 | 2 | 0 |

| Method | V with lowest sampled mean delay | Delay (s/task) | Energy (J/station/frame) |
| --- | --- | --- | --- |
| LDA_G1 | 100.0 | 2.9322 | 196.84 |
| LDA_trueDPP | 100.0 | 2.9539 | 198.67 |
| A_equiv_pooled_topk_b16_G1 | 100.0 | 2.7767 | 184.56 |
| A_equiv_pooled_topk_b16 | 100.0 | 2.7748 | 183.68 |

## Integrity

Verified the accepted Step1 manifest, 175 chunk receipts and 35 canonical reference receipts. The largest replayed true-DPP absolute error was 1.8332e-12. Accepted trajectories passed the state ULP and operation roundoff checks. Physical excess and rounding correction were zero. Frozen evaluated actors were bound to the exact fresh per-seed file and initial and final tensor SHA-256.
