# Path B Milestone 2 algorithm upgrade

**Stage** run. The plan schedules 5 seed pairs. Tables give actual paired n for each comparison. Differences use paired 95% Student t intervals. Method means use seed-level 95% Student t intervals.
The legacy windows are [0, 512) and [256, 512). The RF pass is [34, 108). RF uses frozen checkpoints across the entire [0, 128) episode.
The RF flagship trajectories passed exact frozen-hybrid parity checks for 5 seeds.

## Frozen archive controls

- Step 1 manifest SHA-256 `b02e83ce45b85377f8c79ab2cdb914e001c6482143f39ab022afe81cdfa4534a`
- Step 2 manifest SHA-256 `5748f2a96e9f213cf281e31dd4baf8f3e6a9ba60dc09d8a0fd83090ee0ad88b0`

## Engineering acceptance

| Check | Observed |
| --- | --- |
| accepted pinned gpu | GPU-9bd37703-4d1f-1565-6e12-6630229223e5 |
| archived V seed references | 35 |
| phase1 new chunks | 50 |
| phase3 new chunks | 35 |
| profile verified prefix frames per method | 96 |
| verified true dpp frames | 34400 |
| exogenous mismatches | 0 |
| physical violations | 0 |
| rounding corrections | 0 |
| new heuristic or fallback uses | 0 |
| rf online updates | 0 |
| rf frozen exact seeds | 5 |
| V=.3 exact seeds | 5 |
| new candidate ledger failures | 0 |
| hybrid neighbor batch size | 10 |
| max true dpp abs error | 9.379164112033322e-13 |
| max state fraction of ulp limit | 0.11927301416804548 |
| max error fraction of roundoff bound | 0.8104535705866377 |
| max error fraction of mixed limit | 0.005041440913017199 |

Audited new trajectory rows recorded 1,579,416 BS cache requests, with 226,085 hits, 455,315 misses and 898,016 coalesced requests. Hits plus coalescing accounted for 71.2% of requests.

Legacy flagship adaptation retains the last 512 eligible committed frames in one FIFO. After 64 labels, it updates every 8 completed frames using 64 unique replay slots. Up to half the batch is reserved for corrected examples, defined by a verified successful search move. Random fill may select more corrected examples. RF executes 0 online updates.

## Serial latency after 64 legacy warmup frames

The measured window is [64, 96) on legacy seed 42. The 96-frame scientific prefix was compared with Phase 1. Pure decision wall time excludes training. Closed-loop wall time includes stepping, replay, and any training. Forward timing synchronizes CUDA. The CSV retains strict and inclusive fractions.

| Method | Decision mean / p95 ms | Decision <150 ms | Frame mean / p95 ms | Frame <150 ms | Updates | Training mean ms | Raw forward mean ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Arch1_ResMLP_topk_b16 | 130.12 / 148.42 | 96.9% | 132.08 / 150.28 | 87.5% | 0 | 0.00 | 3.029 |
| Arch2_LocalEquiv_topk_b16 | 125.40 / 157.02 | 90.6% | 127.28 / 158.96 | 90.6% | 0 | 0.00 | 3.182 |
| Arch4_HierAttn_topk_b16 | 137.95 / 171.40 | 78.1% | 139.83 / 173.20 | 71.9% | 0 | 0.00 | 3.418 |
| Arch4_HierAttn_hybrid_b16 | 145.02 / 173.22 | 59.4% | 146.93 / 175.09 | 59.4% | 0 | 0.00 | 3.437 |
| Arch4_HierAttn_hybrid_b16_onlineSD | 131.54 / 163.33 | 87.5% | 135.43 / 165.23 | 81.2% | 4 | 1.90 | 3.432 |

## Offline architecture comparison

The archived 36k DeepSets checkpoints use their archived validation rankings. The three new architectures use the fixed 448/64 per-teacher split. Selection uses pooled average precision, Top-5 precision, and earliest epoch. Reported forward latency includes synchronized warmed single-state inference on the pinned GPU.

| Architecture | Pooled AP | Top-5 precision | Forward mean ms |
| --- | --- | --- | --- |
| DeepSets | 0.4082 | 0.3917 | 1.9791 |
| ResMLP | 0.3802 | 0.3827 | 3.8104 |
| LocalEquiv | 0.3659 | 0.3850 | 3.9962 |
| HierAttn | 0.3855 | 0.3842 | 4.3317 |

## Measured latency and Jain thresholds

The formal measurements missed at least one latency or Jain threshold.

- Unmet on the measured windows or samples · ResMLP GPU forward <4 ms
- Unmet on the measured windows or samples · LocalEquiv GPU forward <4 ms
- Unmet on the measured windows or samples · HierAttn GPU forward <4 ms

The forward target applies to the mean, p95 and observed maximum for every timed checkpoint. The table shows the worst checkpoint for each statistic.

| Architecture | Mean ms | p95 ms | Observed max ms | All <4 ms |
| --- | --- | --- | --- | --- |
| DeepSets | 1.9831 | 2.0691 | 2.1286 | met |
| ResMLP | 4.2759 | 4.4440 | 4.4652 | unmet |
| LocalEquiv | 3.9985 | 4.0223 | 4.1954 | unmet |
| HierAttn | 4.7605 | 5.2139 | 5.3912 | unmet |

Flagship pure decision mean 131.5386 ms. The strict mean <150 ms target was met.

The Jain criterion is applied to the mean across all scheduled seeds for each primary window.

| Window | Mean and 95% CI | Seed 42 | Seed 123 | Seed 456 | Seed 789 | Seed 1000 | Jain ≥0.98 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| legacy/full512 | 0.9999 [0.9997, 1] | 0.999626 | 0.999980 | 0.999953 | 0.999916 | 0.999991 | met |
| rf/pass_window | 0.9969 [0.9938, 1] | 0.996307 | 0.999518 | 0.999027 | 0.993317 | 0.996500 | met |
| legacy/second_half | 0.9996 [0.9989, 1] | 0.999906 | 0.999974 | 0.999918 | 0.998532 | 0.999855 | secondary window |

## Measured comparisons

Paired differences use capped C true DPP b16 for the C comparison. A negative delta favors the flagship for delay, backlog, energy and virtual queue. A positive delta favors it for Jain.

- **legacy / full512**. Did the flagship observed means beat C on all four metrics (delay, backlog, BS energy and Jain)? Yes.
- **rf / pass_window**. Did the flagship observed means beat C on all four metrics (delay, backlog, BS energy and Jain)? Yes.
- **Legacy / full512 baseline gaps**. Did the 95% CIs show narrowing of all three gaps? No.

| Arm / window | Metric | Observed mean favors | Flagship minus C and 95% CI | 95% CI direction | Wins / paired n |
| --- | --- | --- | --- | --- | --- |
| legacy / full512 | Delay penalty (s/task) | flagship | -0.6626 [-0.8405, -0.4847] | 95% CI favors flagship | 5/5 |
| legacy / full512 | Total backlog (Mbit) | flagship | -25.32 [-31.05, -19.59] | 95% CI favors flagship | 5/5 |
| legacy / full512 | BS energy (J/station/frame) | flagship | -42.42 [-54.27, -30.56] | 95% CI favors flagship | 5/5 |
| legacy / full512 | Mean BS virtual-energy queue (J) | flagship | -92.3 [-118.3, -66.31] | 95% CI favors flagship | 5/5 |
| legacy / full512 | LEO route-count Jain index (3 BSs) | flagship | 0.3967 [0.3893, 0.404] | 95% CI favors flagship | 5/5 |
| rf / pass_window | Delay penalty (s/task) | flagship | -0.2595 [-1.06, 0.5406] | 95% CI includes zero | 3/5 |
| rf / pass_window | Total backlog (Mbit) | flagship | -12.26 [-36.9, 12.38] | 95% CI includes zero | 4/5 |
| rf / pass_window | BS energy (J/station/frame) | flagship | -9.393 [-63.49, 44.71] | 95% CI includes zero | 2/5 |
| rf / pass_window | Mean BS virtual-energy queue (J) | flagship | -44.82 [-154.9, 65.24] | 95% CI includes zero | 4/5 |
| rf / pass_window | LEO route-count Jain index (3 BSs) | flagship | 0.4743 [0.3379, 0.6107] | 95% CI favors flagship | 5/5 |
| legacy / second_half | Delay penalty (s/task) | flagship | -0.7403 [-0.9291, -0.5514] | 95% CI favors flagship | 5/5 |
| legacy / second_half | Total backlog (Mbit) | flagship | -27.54 [-33.78, -21.31] | 95% CI favors flagship | 5/5 |
| legacy / second_half | BS energy (J/station/frame) | flagship | -48.81 [-61.83, -35.8] | 95% CI favors flagship | 5/5 |
| legacy / second_half | Mean BS virtual-energy queue (J) | flagship | -102.6 [-130.1, -75.12] | 95% CI favors flagship | 5/5 |
| legacy / second_half | LEO route-count Jain index (3 BSs) | flagship | 0.397 [0.3938, 0.4002] | 95% CI favors flagship | 5/5 |

Gap change compares the absolute flagship-to-LDA_trueDPP difference with the absolute archived A b16-to-LDA_trueDPP difference for the same seed. Negative values indicate a narrower gap. The manifest also records the signed source gaps and the change for each seed.

| Arm / window | Metric | Absolute gap change and 95% CI | Conclusion | Narrower / paired n |
| --- | --- | --- | --- | --- |
| legacy / full512 | Delay penalty (s/task) | -0.5053 [-1.038, 0.02756] | 95% CI includes zero | 4/5 |
| legacy / full512 | Total backlog (Mbit) | -15.55 [-33.42, 2.311] | 95% CI includes zero | 4/5 |
| legacy / full512 | BS energy (J/station/frame) | -54.54 [-88.74, -20.35] | 95% CI shows a narrower gap | 5/5 |
| rf / pass_window | Delay penalty (s/task) | 0.06224 [-0.1903, 0.3148] | 95% CI includes zero | 2/5 |
| rf / pass_window | Total backlog (Mbit) | 1.202 [-6.578, 8.982] | 95% CI includes zero | 3/5 |
| rf / pass_window | BS energy (J/station/frame) | -12.57 [-28.05, 2.919] | 95% CI includes zero | 4/5 |
| legacy / second_half | Delay penalty (s/task) | -0.3661 [-0.9267, 0.1945] | 95% CI includes zero | 4/5 |
| legacy / second_half | Total backlog (Mbit) | -8.86 [-26.93, 9.214] | 95% CI includes zero | 4/5 |
| legacy / second_half | BS energy (J/station/frame) | -48.97 [-87.02, -10.93] | 95% CI shows a narrower gap | 4/5 |

### legacy / full512

| Method | Delay s/task | Backlog Mbit | BS J/station/frame | Jain |
| --- | --- | --- | --- | --- |
| C_trueDPP_b16 | 3.608 [3.538, 3.677] | 36.54 [34.03, 39.06] | 122.1 [118.6, 125.5] | 0.6032 [0.5958, 0.6106] |
| A_equiv_pooled_topk_b16 | 3.648 [3.521, 3.775] | 33.76 [29.69, 37.83] | 146.4 [137.2, 155.6] | 0.9943 [0.987, 1.002] |
| Arch1_ResMLP_topk_b16 | 3.701 [3.604, 3.799] | 38.86 [35.52, 42.2] | 135.3 [130, 140.7] | 0.9851 [0.9672, 1.003] |
| Arch2_LocalEquiv_topk_b16 | 3.325 [3.289, 3.36] | 23.16 [22.39, 23.94] | 116.9 [113.2, 120.7] | 0.9991 [0.9986, 0.9996] |
| Arch4_HierAttn_topk_b16 | 3.74 [3.608, 3.872] | 36.16 [32.12, 40.2] | 149.6 [139.2, 160] | 0.9983 [0.9952, 1.001] |
| Arch4_HierAttn_hybrid_b16 | 3.417 [3.174, 3.659] | 25.74 [18.41, 33.06] | 113.8 [96.68, 131] | 0.9992 [0.9982, 1] |
| Arch4_HierAttn_hybrid_b16_onlineSD | 2.945 [2.808, 3.082] | 11.22 [6.864, 15.58] | 79.63 [69.82, 89.45] | 0.9999 [0.9997, 1] |

| Flagship minus | Metric | Delta and 95% CI | Direction | Wins / pairs |
| --- | --- | --- | --- | --- |
| C_trueDPP_b16 | Delay penalty (s/task) | -0.6626 [-0.8405, -0.4847] | below_zero | 5/5 |
| C_trueDPP_b16 | Total backlog (Mbit) | -25.32 [-31.05, -19.59] | below_zero | 5/5 |
| C_trueDPP_b16 | BS energy (J/station/frame) | -42.42 [-54.27, -30.56] | below_zero | 5/5 |
| C_trueDPP_b16 | Mean BS virtual-energy queue (J) | -92.3 [-118.3, -66.31] | below_zero | 5/5 |
| C_trueDPP_b16 | LEO route-count Jain index (3 BSs) | 0.3967 [0.3893, 0.404] | above_zero | 5/5 |
| A_equiv_pooled_topk_b16 | Delay penalty (s/task) | -0.703 [-0.9019, -0.504] | below_zero | 5/5 |
| A_equiv_pooled_topk_b16 | Total backlog (Mbit) | -22.53 [-28.93, -16.14] | below_zero | 5/5 |
| A_equiv_pooled_topk_b16 | BS energy (J/station/frame) | -66.8 [-82.81, -50.8] | below_zero | 5/5 |
| A_equiv_pooled_topk_b16 | Mean BS virtual-energy queue (J) | -82.73 [-110.7, -54.8] | below_zero | 5/5 |
| A_equiv_pooled_topk_b16 | LEO route-count Jain index (3 BSs) | 0.005623 [-0.001689, 0.01294] | includes_zero | 5/5 |

### rf / pass_window

| Method | Delay s/task | Backlog Mbit | BS J/station/frame | Jain |
| --- | --- | --- | --- | --- |
| C_trueDPP_b16 | 3.937 [3.458, 4.415] | 45.4 [30.23, 60.57] | 139.8 [110.8, 168.8] | 0.5227 [0.3868, 0.6585] |
| A_equiv_pooled_topk_b16 | 3.615 [3.395, 3.835] | 31.93 [26.09, 37.78] | 142.9 [122.4, 163.5] | 0.9724 [0.9351, 1.01] |
| Arch1_ResMLP_topk_b16 | 3.499 [3.227, 3.771] | 31.68 [23.27, 40.09] | 120.6 [102.7, 138.6] | 0.9776 [0.9623, 0.993] |
| Arch2_LocalEquiv_topk_b16 | 3.35 [2.96, 3.74] | 23.69 [11.34, 36.03] | 116.5 [84.63, 148.3] | 0.9871 [0.9778, 0.9963] |
| Arch4_HierAttn_topk_b16 | 3.647 [3.467, 3.826] | 33.17 [28.42, 37.93] | 140.7 [126.1, 155.2] | 0.9831 [0.9618, 1.004] |
| Arch4_HierAttn_hybrid_b16 | 3.677 [3.346, 4.008] | 33.14 [23.41, 42.87] | 130.4 [105, 155.7] | 0.9969 [0.9938, 1] |
| Arch4_HierAttn_hybrid_b16_onlineSD | 3.677 [3.346, 4.008] | 33.14 [23.41, 42.87] | 130.4 [105, 155.7] | 0.9969 [0.9938, 1] |

| Flagship minus | Metric | Delta and 95% CI | Direction | Wins / pairs |
| --- | --- | --- | --- | --- |
| C_trueDPP_b16 | Delay penalty (s/task) | -0.2595 [-1.06, 0.5406] | includes_zero | 3/5 |
| C_trueDPP_b16 | Total backlog (Mbit) | -12.26 [-36.9, 12.38] | includes_zero | 4/5 |
| C_trueDPP_b16 | BS energy (J/station/frame) | -9.393 [-63.49, 44.71] | includes_zero | 2/5 |
| C_trueDPP_b16 | Mean BS virtual-energy queue (J) | -44.82 [-154.9, 65.24] | includes_zero | 4/5 |
| C_trueDPP_b16 | LEO route-count Jain index (3 BSs) | 0.4743 [0.3379, 0.6107] | above_zero | 5/5 |
| A_equiv_pooled_topk_b16 | Delay penalty (s/task) | 0.06224 [-0.1903, 0.3148] | includes_zero | 2/5 |
| A_equiv_pooled_topk_b16 | Total backlog (Mbit) | 1.202 [-6.578, 8.982] | includes_zero | 3/5 |
| A_equiv_pooled_topk_b16 | BS energy (J/station/frame) | -12.57 [-28.05, 2.919] | includes_zero | 4/5 |
| A_equiv_pooled_topk_b16 | Mean BS virtual-energy queue (J) | 14.21 [-25.46, 53.88] | includes_zero | 2/5 |
| A_equiv_pooled_topk_b16 | LEO route-count Jain index (3 BSs) | 0.02457 [-0.01086, 0.05999] | includes_zero | 5/5 |

### legacy / second_half

| Method | Delay s/task | Backlog Mbit | BS J/station/frame | Jain |
| --- | --- | --- | --- | --- |
| C_trueDPP_b16 | 3.595 [3.522, 3.668] | 35.97 [33.07, 38.88] | 121.7 [117.6, 125.9] | 0.6026 [0.5989, 0.6064] |
| A_equiv_pooled_topk_b16 | 3.666 [3.515, 3.816] | 34.17 [29.75, 38.58] | 147.3 [136.3, 158.3] | 0.9896 [0.9769, 1.002] |
| Arch1_ResMLP_topk_b16 | 3.74 [3.594, 3.887] | 40.17 [35.28, 45.05] | 137.7 [129.5, 145.9] | 0.9817 [0.9562, 1.007] |
| Arch2_LocalEquiv_topk_b16 | 3.287 [3.192, 3.382] | 22.09 [19.64, 24.54] | 114.3 [106.2, 122.4] | 0.9979 [0.9941, 1.002] |
| Arch4_HierAttn_topk_b16 | 3.773 [3.64, 3.906] | 37.21 [33.2, 41.23] | 153.3 [142.4, 164.2] | 0.9963 [0.992, 1.001] |
| Arch4_HierAttn_hybrid_b16 | 3.509 [3.292, 3.727] | 28.6 [22.12, 35.09] | 120.4 [105.6, 135.3] | 0.9978 [0.9971, 0.9985] |
| Arch4_HierAttn_hybrid_b16_onlineSD | 2.855 [2.715, 2.994] | 8.428 [4.107, 12.75] | 72.91 [62.2, 83.63] | 0.9996 [0.9989, 1] |

| Flagship minus | Metric | Delta and 95% CI | Direction | Wins / pairs |
| --- | --- | --- | --- | --- |
| C_trueDPP_b16 | Delay penalty (s/task) | -0.7403 [-0.9291, -0.5514] | below_zero | 5/5 |
| C_trueDPP_b16 | Total backlog (Mbit) | -27.54 [-33.78, -21.31] | below_zero | 5/5 |
| C_trueDPP_b16 | BS energy (J/station/frame) | -48.81 [-61.83, -35.8] | below_zero | 5/5 |
| C_trueDPP_b16 | Mean BS virtual-energy queue (J) | -102.6 [-130.1, -75.12] | below_zero | 5/5 |
| C_trueDPP_b16 | LEO route-count Jain index (3 BSs) | 0.397 [0.3938, 0.4002] | above_zero | 5/5 |
| A_equiv_pooled_topk_b16 | Delay penalty (s/task) | -0.811 [-1.031, -0.5906] | below_zero | 5/5 |
| A_equiv_pooled_topk_b16 | Total backlog (Mbit) | -25.74 [-32.48, -19] | below_zero | 5/5 |
| A_equiv_pooled_topk_b16 | BS energy (J/station/frame) | -74.36 [-92.06, -56.66] | below_zero | 5/5 |
| A_equiv_pooled_topk_b16 | Mean BS virtual-energy queue (J) | -97.29 [-126.9, -67.7] | below_zero | 5/5 |
| A_equiv_pooled_topk_b16 | LEO route-count Jain index (3 BSs) | 0.01007 [-0.002756, 0.0229] | includes_zero | 5/5 |

### rf / continuous_all

| Method | Delay s/task | Backlog Mbit | BS J/station/frame | Jain |
| --- | --- | --- | --- | --- |
| C_trueDPP_b16 | 4.299 [4.019, 4.579] | 57.74 [49.04, 66.44] | 155.9 [138.6, 173.1] | 0.5248 [0.3915, 0.6582] |
| A_equiv_pooled_topk_b16 | 4.116 [3.983, 4.249] | 50.04 [46.7, 53.37] | 159.1 [147.5, 170.8] | 0.9753 [0.9422, 1.008] |
| Arch1_ResMLP_topk_b16 | 4.062 [3.896, 4.228] | 50.43 [45.04, 55.83] | 145.2 [135.1, 155.4] | 0.9758 [0.9589, 0.9927] |
| Arch2_LocalEquiv_topk_b16 | 3.983 [3.755, 4.211] | 45.93 [38.79, 53.06] | 142.9 [124.1, 161.6] | 0.9871 [0.9774, 0.9968] |
| Arch4_HierAttn_topk_b16 | 4.134 [4.04, 4.228] | 50.71 [48.32, 53.1] | 157.2 [149, 165.4] | 0.9848 [0.9668, 1.003] |
| Arch4_HierAttn_hybrid_b16 | 4.155 [3.958, 4.352] | 50.92 [45.28, 56.55] | 151 [137.9, 164.2] | 0.9968 [0.9935, 1] |
| Arch4_HierAttn_hybrid_b16_onlineSD | 4.155 [3.958, 4.352] | 50.92 [45.28, 56.55] | 151 [137.9, 164.2] | 0.9968 [0.9935, 1] |

| Flagship minus | Metric | Delta and 95% CI | Direction | Wins / pairs |
| --- | --- | --- | --- | --- |
| C_trueDPP_b16 | Delay penalty (s/task) | -0.1438 [-0.6146, 0.327] | includes_zero | 3/5 |
| C_trueDPP_b16 | Total backlog (Mbit) | -6.823 [-20.95, 7.301] | includes_zero | 3/5 |
| C_trueDPP_b16 | BS energy (J/station/frame) | -4.833 [-35.17, 25.5] | includes_zero | 2/5 |
| C_trueDPP_b16 | Mean BS virtual-energy queue (J) | -24.62 [-86.62, 37.39] | includes_zero | 3/5 |
| C_trueDPP_b16 | LEO route-count Jain index (3 BSs) | 0.472 [0.3383, 0.6057] | above_zero | 5/5 |
| A_equiv_pooled_topk_b16 | Delay penalty (s/task) | 0.03859 [-0.1227, 0.1999] | includes_zero | 3/5 |
| A_equiv_pooled_topk_b16 | Total backlog (Mbit) | 0.8811 [-3.902, 5.664] | includes_zero | 3/5 |
| A_equiv_pooled_topk_b16 | BS energy (J/station/frame) | -8.108 [-16.31, 0.09218] | includes_zero | 4/5 |
| A_equiv_pooled_topk_b16 | Mean BS virtual-energy queue (J) | 8.683 [-15.33, 32.7] | includes_zero | 2/5 |
| A_equiv_pooled_topk_b16 | LEO route-count Jain index (3 BSs) | 0.02153 [-0.008864, 0.05192] | includes_zero | 5/5 |

### rf / post_pass

| Method | Delay s/task | Backlog Mbit | BS J/station/frame | Jain |
| --- | --- | --- | --- | --- |
| C_trueDPP_b16 | 4.772 [4.618, 4.926] | 74.73 [69.25, 80.2] | 172.6 [165.8, 179.3] | 0.48 [0.3104, 0.6496] |
| A_equiv_pooled_topk_b16 | 4.795 [4.657, 4.932] | 75.24 [69.47, 81] | 181.8 [172.1, 191.5] | 0.4564 [0.2472, 0.6657] |
| Arch1_ResMLP_topk_b16 | 4.875 [4.734, 5.015] | 78.71 [74.29, 83.14] | 175.4 [163.6, 187.2] | 0.4882 [0.3063, 0.6701] |
| Arch2_LocalEquiv_topk_b16 | 4.923 [4.792, 5.053] | 79.46 [75.47, 83.45] | 175.4 [167.9, 182.9] | 0.5462 [0.3764, 0.7161] |
| Arch4_HierAttn_topk_b16 | 4.791 [4.659, 4.923] | 74.97 [72.95, 76.99] | 177.8 [166.2, 189.3] | 0.3725 [0.2477, 0.4974] |
| Arch4_HierAttn_hybrid_b16 | 4.812 [4.695, 4.928] | 76.43 [73.07, 79.78] | 176.4 [171.8, 181] | 0.5544 [0.3782, 0.7307] |
| Arch4_HierAttn_hybrid_b16_onlineSD | 4.812 [4.695, 4.928] | 76.43 [73.07, 79.78] | 176.4 [171.8, 181] | 0.5544 [0.3782, 0.7307] |

| Flagship minus | Metric | Delta and 95% CI | Direction | Wins / pairs |
| --- | --- | --- | --- | --- |
| C_trueDPP_b16 | Delay penalty (s/task) | 0.03995 [-0.1826, 0.2625] | includes_zero | 2/5 |
| C_trueDPP_b16 | Total backlog (Mbit) | 1.702 [-6.254, 9.658] | includes_zero | 2/5 |
| C_trueDPP_b16 | BS energy (J/station/frame) | 3.826 [-6.064, 13.72] | includes_zero | 2/5 |
| C_trueDPP_b16 | Mean BS virtual-energy queue (J) | 8.298 [-32.39, 48.99] | includes_zero | 2/5 |
| C_trueDPP_b16 | LEO route-count Jain index (3 BSs) | 0.07445 [-0.1559, 0.3048] | includes_zero | 4/5 |
| A_equiv_pooled_topk_b16 | Delay penalty (s/task) | 0.0167 [-0.2153, 0.2487] | includes_zero | 3/5 |
| A_equiv_pooled_topk_b16 | Total backlog (Mbit) | 1.192 [-6.519, 8.903] | includes_zero | 2/5 |
| A_equiv_pooled_topk_b16 | BS energy (J/station/frame) | -5.393 [-18.46, 7.676] | includes_zero | 3/5 |
| A_equiv_pooled_topk_b16 | Mean BS virtual-energy queue (J) | 2.989 [-33.76, 39.74] | includes_zero | 2/5 |
| A_equiv_pooled_topk_b16 | LEO route-count Jain index (3 BSs) | 0.09804 [-0.2287, 0.4248] | includes_zero | 3/5 |

## V sweep

All V cases start from the corresponding fresh offline checkpoint. The V = 0.3 trajectories matched Phase 1 exactly for 5 seeds. The 180 J/station/frame line is the average BS budget. Per-seed observations and paired deltas are in the CSVs.

| Window | V | BS energy and 95% CI | Observed mean ≤180 J |
| --- | --- | --- | --- |
| full512 | 0.01 | 101.9 [73.34, 130.5] | yes |
| second_half | 0.01 | 92.11 [57.1, 127.1] | yes |
| full512 | 0.1 | 75.58 [61.47, 89.69] | yes |
| second_half | 0.1 | 67.33 [50.69, 83.96] | yes |
| full512 | 0.3 | 79.63 [69.82, 89.45] | yes |
| second_half | 0.3 | 72.91 [62.2, 83.63] | yes |
| full512 | 1 | 142.4 [125.5, 159.4] | yes |
| second_half | 1 | 132.9 [109.9, 155.8] | yes |
| full512 | 3 | 180.4 [178, 182.8] | no |
| second_half | 3 | 179.6 [178.7, 180.4] | yes |
| full512 | 10 | 171.2 [157.9, 184.5] | yes |
| second_half | 10 | 179.9 [170.5, 189.3] | yes |
| full512 | 100 | 190.9 [186.6, 195.2] | no |
| second_half | 100 | 182.6 [176.5, 188.6] | no |
