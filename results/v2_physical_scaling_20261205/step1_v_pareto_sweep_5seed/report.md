# Path B physical objective V sweep

Verified 175 sealed chunks and 89600 frames. Maximum raw physical excess by bound was {'bs_frequency': 0.0, 'sat_energy': 0.0, 'sat_frequency': 0.0}. Maximum true DPP absolute error was 3.69482e-12. The largest fractions of the state ULP limit, operation envelope and mixed tolerance were 0.117278, 0.849423 and 0.0198083, respectively.

Explicit rounding-correction ledgers were present in 0 frames. All logged corrections were zero and raw limits were audited on every frame.

Both native LDA methods use sequential coordinate proposals, cold-start actors and the same online update schedule. Only their upper score mode differs. The true DPP climb uses a 16-candidate budget. MTD uses the historical two-per-station route rule and COB uses no satellite routes. Native LDA actors ran on the pinned RTX 4090. The resource solvers and three actor-free policies ran on CPU.

The canonical workload and channel hashes were independently derived in each V/seed case. Each trajectory used a frozen legacy tape and its raw inputs were checked against the canonical list. The reference lists also matched across V within each seed.

The host GPU gate returned PASS for NVIDIA GeForce RTX 4090 (`9bd37703-4d1f-1565-6e12-6630229223e5`, CUDA 12.1). The log is `attempts/311769c7a9f54037820d901c24567258/formal_gpu_gate.log` with SHA-256 `3b66c9f2f53b51de1bcd38961cf5be1d7327838b117f2ecec856c27e62956cfe`.

The checkout was `/home/hp/projects/LDA/Undergraduate-Thesis-Research-Record` at `65a3f40c721e160f1af8bb10f96f438a282c9f77`. Results were written to `/home/hp/projects/LDA/Undergraduate-Thesis-Research-Record/results/v2_physical_scaling_20261205/step1_v_pareto_sweep_5seed`. Python 3.11.16, NumPy 2.4.6, SciPy 1.17.1, PyTorch 2.5.1+cu121 and Matplotlib 3.11.1 were used with 12 workers.

All trajectories used 512 legacy frames, 3 BSs, 10 users per BS, a 5 s frame, coupled KKT and legacy old-BS service. The physical queue reference was 12 Mbit and beta was 1. The workload, channel and policy seeds were 42, 123, 456, 789, 1000. Source hashes, per-V coefficients, exact configs, canonical input list seals and every trajectory receipt are in the completion manifest. [Manifest](manifest.json)

| Source | SHA-256 |
|:---|:---|
| `config.py` | `0ccc90557aa2e83e619a9aef48b7942cfd2c24bc9d8617645b366603eb18448d` |
| `utils/objective.py` | `3b29af9463cd015448aa5423133c1f2fe77a3317c5fcf34427bdb202f65908a1` |
| `analysis/run_v2_physical_v_sweep.py` | `298c33ad439b45a3297e196701b8a2f2c9a97784d0b7510439c74f17666c4841` |
| `analysis/scale_3x10_trajectory.py` | `891c305fbbf31425d82d660fbb834791e20d8efcadcb653ff59b650bdf41de55` |
| `scripts/formal_gpu_gate` | `c034533b4d6814ac14c9c5e2194f30cf8c53a64dcf2a948edc863c2a3c3a7c00` |

| Method | Audited trajectories | Candidates per frame (min–max) | Online updates |
|:---|---:|:---|---:|
| LDA_G1 | 35 | 3–135 | 5460 |
| LDA_trueDPP | 35 | 4–135 | 5460 |
| C_trueDPP_b16 | 35 | 16–16 | 0 |
| MTD | 35 | 1–1 | 0 |
| COB | 35 | 1–1 | 0 |

Each window uses the logged delay penalty per task, total backlog after the frame, real BS energy per station per frame and the mean BS virtual-energy queue after the frame. Jain is calculated per seed from the three summed station LEO route counts. No LEO routes makes Jain undefined. The CSVs contain the individual seed data, sample SDs, pointwise 95% Student-t intervals, and paired native true DPP minus G1 differences.

## Future native LDA true DPP baseline

Recommend V = 0.3. Its second-half mean delay was 3.0771 s/task with 16.8671 Mbit backlog. It measured 85.6069 J in the second half and 80.3484 J over all 512 frames per station per frame. The counts of seeds at or below 180 J were 5/5 and 5/5, respectively. The tables give the energy intervals and virtual-queue diagnostics for both windows.

The rule uses the finite second-half five-seed mean energy at or below 180 J. It filters the measured feasible native true DPP points to the delay–backlog–energy nondominated set, then minimizes delay, backlog, energy and V in that order.

The budget is assessed from window averages across seeds and stations. The sample covers five seeds, a discrete V grid and a 512-frame horizon. Finite-window observations provide empirical feasibility and theoretical steady-state feasibility requires longer or separate evidence. Positive late queue growth and large queue magnitudes can be seen in the per-seed diagnostics and are relevant even when the mean energy is feasible.

## full512 [0, 512)

| V | Method | Delay (s/task) | Backlog (Mbit) | Energy (J/station/frame) | Virtual queue (J) | Jain |
|---:|:---|---:|---:|---:|---:|---:|
| 0.01 | LDA_G1 | 8.78705 | 219.167 | 173.889 | 855.567 | 0.987145 |
| 0.01 | LDA_trueDPP | 3.74291 | 40.5233 | 93.2041 | 88.8246 | 0.972059 |
| 0.01 | C_trueDPP_b16 | 4.27379 | 66.4181 | 117.861 | 126.461 | 0.625791 |
| 0.01 | MTD | 5.01607 | 107.665 | 153.21 | 190.431 | 1 |
| 0.01 | COB | 6.18768 | 133.668 | 169.668 | 239.553 | undefined |
| 0.1 | LDA_G1 | 5.60624 | 120.561 | 177.075 | 669.26 | 0.928193 |
| 0.1 | LDA_trueDPP | 3.07242 | 16.8147 | 75.7623 | 40.8012 | 0.995111 |
| 0.1 | C_trueDPP_b16 | 3.93125 | 50.0032 | 117.352 | 131.856 | 0.612815 |
| 0.1 | MTD | 4.25274 | 68.2528 | 136.955 | 178.894 | 1 |
| 0.1 | COB | 5.53374 | 102.922 | 173.242 | 254.396 | undefined |
| 0.3 | LDA_G1 | 4.62412 | 80.0664 | 176.643 | 317.094 | 0.966857 |
| 0.3 | LDA_trueDPP | 2.99229 | 13.6689 | 80.3484 | 55.9999 | 0.990467 |
| 0.3 | C_trueDPP_b16 | 3.6076 | 36.5438 | 122.051 | 138.602 | 0.603204 |
| 0.3 | MTD | 3.82967 | 46.8017 | 138.377 | 175.221 | 1 |
| 0.3 | COB | 4.78436 | 72.9481 | 177.587 | 264.07 | undefined |
| 1 | LDA_G1 | 4.113 | 53.1159 | 180.249 | 517.717 | 0.901844 |
| 1 | LDA_trueDPP | 3.41263 | 25.8828 | 129.758 | 280.937 | 0.958195 |
| 1 | C_trueDPP_b16 | 3.48999 | 29.8905 | 135.361 | 295.243 | 0.612712 |
| 1 | MTD | 3.78713 | 39.384 | 163.05 | 355.21 | 1 |
| 1 | COB | 4.28076 | 51.6979 | 180.641 | 486.329 | undefined |
| 3 | LDA_G1 | 4.04488 | 49.0602 | 181.979 | 1407.92 | 0.970699 |
| 3 | LDA_trueDPP | 3.86168 | 41.2898 | 171.255 | 1233.79 | 0.927552 |
| 3 | C_trueDPP_b16 | 3.50879 | 30.8778 | 140.007 | 864.608 | 0.619079 |
| 3 | MTD | 3.92419 | 42.6681 | 176.604 | 1125.13 | 1 |
| 3 | COB | 4.21909 | 49.6418 | 182.189 | 1352.21 | undefined |
| 10 | LDA_G1 | 3.95194 | 47.0064 | 187.553 | 4323.87 | 0.920971 |
| 10 | LDA_trueDPP | 3.91082 | 45.1951 | 184.716 | 4181.97 | 0.918776 |
| 10 | C_trueDPP_b16 | 3.50261 | 31.7185 | 146.271 | 2831.9 | 0.614442 |
| 10 | MTD | 2.65081 | 6.50164 | 123.696 | 253.839 | 1 |
| 10 | COB | 4.19198 | 49.7088 | 189.045 | 4352.47 | undefined |
| 100 | LDA_G1 | 2.82518 | 17.0158 | 201.52 | 10975 | 0.850867 |
| 100 | LDA_trueDPP | 2.83408 | 17.1784 | 201.491 | 10979.2 | 0.861397 |
| 100 | C_trueDPP_b16 | 3.00259 | 20.6006 | 187.846 | 15695 | 0.511049 |
| 100 | MTD | 2.65937 | 8.67796 | 147.477 | 765.547 | 1 |
| 100 | COB | 3.63787 | 37.3773 | 251.18 | 27839.4 | undefined |

Native true DPP energy feasibility and sensitivity by V. Queue change uses the mean across stations at the final boundary minus the mean at the opening boundary. The final maximum is across stations and seeds.

| V | Feasible | Feasible frontier | Energy 95% CI | Seeds ≤180 J | Mean queue (J) | Seeds with positive queue change | Mean queue change (J) | Max final queue (J) |
|---:|:---|:---|:---|---:|---:|---:|---:|---:|
| 0.01 | yes | no | [67.2118, 119.196] | 5/5 | 88.8246 | 5/5 | 236.192 | 1352.74 |
| 0.1 | yes | yes | [58.8593, 92.6652] | 5/5 | 40.8012 | 2/5 | 41.5247 | 580.576 |
| 0.3 | yes | yes | [63.0336, 97.6632] | 5/5 | 55.9999 | 3/5 | 35.4237 | 280.701 |
| 1 | yes | no | [87.9486, 171.567] | 5/5 | 280.937 | 5/5 | 541.417 | 867.37 |
| 3 | yes | no | [160.119, 182.391] | 5/5 | 1233.79 | 5/5 | 1338.89 | 1880.17 |
| 10 | no | no | [181.993, 187.44] | 0/5 | 4181.97 | 5/5 | 4744.38 | 5119.58 |
| 100 | no | no | [173.805, 229.177] | 1/5 | 10979.2 | 5/5 | 21126 | 39466.3 |

Paired native true DPP delay differences (true DPP minus G1).

| V | Mean (s/task) | 95% CI | Wins / ties / losses / undefined |
|---:|---:|:---|:---|
| 0.01 | -5.04414 | [-6.00275, -4.08554] | 5 / 0 / 0 / 0 |
| 0.1 | -2.53382 | [-2.94601, -2.12162] | 5 / 0 / 0 / 0 |
| 0.3 | -1.63183 | [-1.88133, -1.38232] | 5 / 0 / 0 / 0 |
| 1 | -0.700373 | [-1.1574, -0.243342] | 5 / 0 / 0 / 0 |
| 3 | -0.183203 | [-0.3494, -0.0170063] | 5 / 0 / 0 / 0 |
| 10 | -0.0411296 | [-0.0842671, 0.00200799] | 4 / 0 / 1 / 0 |
| 100 | 0.00890663 | [-0.0590179, 0.0768312] | 2 / 0 / 3 / 0 |

## second_half [256, 512)

| V | Method | Delay (s/task) | Backlog (Mbit) | Energy (J/station/frame) | Virtual queue (J) | Jain |
|---:|:---|---:|---:|---:|---:|---:|
| 0.01 | LDA_G1 | 8.76617 | 218.567 | 175.071 | 951.83 | 0.964007 |
| 0.01 | LDA_trueDPP | 3.96688 | 49.3482 | 103.617 | 114.748 | 0.941926 |
| 0.01 | C_trueDPP_b16 | 4.31214 | 67.7481 | 119.731 | 128.609 | 0.627952 |
| 0.01 | MTD | 5.03533 | 108.326 | 153.72 | 191.335 | 1 |
| 0.01 | COB | 6.18107 | 133.182 | 169.171 | 236.177 | undefined |
| 0.1 | LDA_G1 | 5.53024 | 118.372 | 181.586 | 955.527 | 0.784248 |
| 0.1 | LDA_trueDPP | 3.12873 | 19.2172 | 79.436 | 49.6632 | 0.998745 |
| 0.1 | C_trueDPP_b16 | 3.95954 | 50.7888 | 119.046 | 134.285 | 0.613897 |
| 0.1 | MTD | 4.28228 | 69.4372 | 138.097 | 182.244 | 1 |
| 0.1 | COB | 5.55097 | 103.17 | 172.884 | 258.1 | undefined |
| 0.3 | LDA_G1 | 4.65667 | 81.5487 | 178.114 | 332.083 | 0.902089 |
| 0.3 | LDA_trueDPP | 3.0771 | 16.8671 | 85.6069 | 70.5945 | 0.996716 |
| 0.3 | C_trueDPP_b16 | 3.59491 | 35.9717 | 121.727 | 136.495 | 0.602647 |
| 0.3 | MTD | 3.85972 | 47.973 | 139.421 | 181.532 | 1 |
| 0.3 | COB | 4.78059 | 72.5168 | 177.772 | 262.159 | undefined |
| 1 | LDA_G1 | 4.10529 | 52.1718 | 179.796 | 518.645 | 0.874 |
| 1 | LDA_trueDPP | 3.65833 | 33.69 | 151.19 | 365.824 | 0.939674 |
| 1 | C_trueDPP_b16 | 3.51841 | 30.5221 | 135.462 | 305.252 | 0.616051 |
| 1 | MTD | 3.80249 | 39.7361 | 163.829 | 360.337 | 1 |
| 1 | COB | 4.30289 | 52.2782 | 180.086 | 494.825 | undefined |
| 3 | LDA_G1 | 4.07053 | 49.3321 | 179.71 | 1436.03 | 0.974349 |
| 3 | LDA_trueDPP | 4.02253 | 46.1126 | 179.717 | 1387.4 | 0.907008 |
| 3 | C_trueDPP_b16 | 3.55018 | 32.0607 | 140.509 | 901.744 | 0.62308 |
| 3 | MTD | 3.98188 | 44.3498 | 177.057 | 1173.62 | 1 |
| 3 | COB | 4.23251 | 49.9352 | 179.326 | 1362.59 | undefined |
| 10 | LDA_G1 | 4.07871 | 50.1649 | 180.471 | 4685.48 | 0.903107 |
| 10 | LDA_trueDPP | 4.06686 | 49.3427 | 180.844 | 4633.73 | 0.891192 |
| 10 | C_trueDPP_b16 | 3.59879 | 34.1048 | 141.107 | 3099.14 | 0.624097 |
| 10 | MTD | 2.65156 | 6.59732 | 125.092 | 264.254 | 1 |
| 10 | COB | 4.30493 | 52.6313 | 180.171 | 4684.84 | undefined |
| 100 | LDA_G1 | 2.9322 | 18.7898 | 196.842 | 14721.7 | 0.783444 |
| 100 | LDA_trueDPP | 2.95385 | 19.3405 | 198.666 | 15318.6 | 0.745201 |
| 100 | C_trueDPP_b16 | 3.16756 | 23.4854 | 171.51 | 20219 | 0.529089 |
| 100 | MTD | 2.6598 | 8.82855 | 149.369 | 828.111 | 1 |
| 100 | COB | 3.87655 | 41.294 | 201.617 | 34019.6 | undefined |

Native true DPP energy feasibility and sensitivity by V. Queue change uses the mean across stations at the final boundary minus the mean at the opening boundary. The final maximum is across stations and seeds.

| V | Feasible | Feasible frontier | Energy 95% CI | Seeds ≤180 J | Mean queue (J) | Seeds with positive queue change | Mean queue change (J) | Max final queue (J) |
|---:|:---|:---|:---|---:|---:|---:|---:|---:|
| 0.01 | yes | no | [85.2433, 121.991] | 5/5 | 114.748 | 4/5 | 169.709 | 1352.74 |
| 0.1 | yes | yes | [65.2153, 93.6567] | 5/5 | 49.6632 | 2/5 | 41.5247 | 580.576 |
| 0.3 | yes | yes | [70.6569, 100.557] | 5/5 | 70.5945 | 3/5 | 35.4237 | 280.701 |
| 1 | yes | no | [116.601, 185.779] | 5/5 | 365.824 | 4/5 | 257.626 | 867.37 |
| 3 | yes | no | [178.129, 181.306] | 4/5 | 1387.4 | 1/5 | -54.6199 | 1880.17 |
| 10 | no | no | [179.596, 182.092] | 0/5 | 4633.73 | 5/5 | 216.063 | 5119.58 |
| 100 | no | no | [169.338, 227.994] | 0/5 | 15318.6 | 5/5 | 10562.8 | 39466.3 |

Paired native true DPP delay differences (true DPP minus G1).

| V | Mean (s/task) | 95% CI | Wins / ties / losses / undefined |
|---:|---:|:---|:---|
| 0.01 | -4.79929 | [-5.23181, -4.36677] | 5 / 0 / 0 / 0 |
| 0.1 | -2.40152 | [-2.66219, -2.14084] | 5 / 0 / 0 / 0 |
| 0.3 | -1.57958 | [-1.81357, -1.34559] | 5 / 0 / 0 / 0 |
| 1 | -0.446963 | [-0.891355, -0.00257158] | 5 / 0 / 0 / 0 |
| 3 | -0.0479962 | [-0.0984218, 0.0024293] | 4 / 0 / 1 / 0 |
| 10 | -0.0118543 | [-0.0564673, 0.0327586] | 2 / 0 / 3 / 0 |
| 100 | 0.0216526 | [-0.107259, 0.150564] | 2 / 0 / 3 / 0 |
