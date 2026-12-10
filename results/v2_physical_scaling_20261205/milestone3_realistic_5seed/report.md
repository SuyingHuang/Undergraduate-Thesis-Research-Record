# Path B Milestone 3 · Realistic workload and RF adaptation

**Formal protocol.** Seeds 42, 123, 456, 789, and 1000.

## Scenarios and evidence

- S1 uses the asymmetric workload with BS0 as the hotspot. S1 and S2 use `[0,512)` and `[256,512)` when complete.
- S2 rotates the hotspots through BS0, BS1, BS2, then BS0+BS1 over `[0,128)`, `[128,256)`, `[256,384)`, and `[384,512)`. Phase statistics require full phase coverage.
- S3 uses the exact accepted Step 2/Milestone 2 RF sequence and archival allocations. The full horizon is `[0,128)`. The RF pass is `[34,108)`, with pre-pass `[0,34)` and post-pass `[108,128)`. A prefix contributes a pass statistic only if it covers all 74 pass frames.
- New neural treatments start from the matched-seed frozen Milestone 2 checkpoint. RF frozen-versus-fastSD contrasts isolate online adaptation within an architecture and search policy. The HierAttn frozen comparison uses the accepted archived control. Archive replay preserves original actions, allocations, and timing fields.
- The two legacy LDA anchors preserve native online training under the b≤16 budget. The S1/S2 policy protocol uses no heuristic fallback.

## Measurement and uncertainty

- Mean task PAoI is the mean of the exact 3×10 delay-penalty matrix per frame and then across frames. Pooled task penalty P95 pools those task entries inside each seed/window. Its seed mean summarizes five seed-level percentiles.
- Accumulated task delay P95 bounds describe completion of positive-size tasks born in the window. The per-task lower and upper endpoints come from `task_delay_lower_s` and `task_delay_upper_s`. Later `task_delay_resolutions` supply upper bounds for earlier tasks through the last observed frame of the window. Quantiles of those endpoint populations bound the task completion quantile. Missing upper endpoints remain open. Missing lower endpoints use zero when the cohort has some evidence. A blank per-seed upper-bound cell with supplied bounds indicates an open quantile bound. Exact and finite-bound counts describe coverage. A window with no supplied endpoints has no reported estimate.
- Delay Jain uses the three station mean PAoI penalties. Worst station backlog and delay use the maximum after computing each station mean within the window. Network backlog sums the post-frame BS and satellite queues in Mbit. BS energy is the realized station/frame mean and BS virtual queue is the post-frame station/frame mean.
- Hotspot LEO share divides assignments to current hotspot stations by all LEO assignments in the window, with a blank value when the denominator is zero. S2 tracking sums counts over a trailing 16-frame span within the current phase, then averages each seed’s defined ratio. Station shares use the same denominator. Backlog tracking averages the same trailing frames.
- Uplink component means use the same cohort of positive-size, selected offloaded tasks. Transmission includes propagation. Local transmission is zero. Computation measures actual current-task service as cycles per bit times processed bits divided by assigned frequency (UE frequency cap for local service). Component fields exclude queue waits and future portions. Transmission share uses total transmission divided by total transmission plus computation.
- The seed is the unit of inference. Intervals are unadjusted two-sided 95% Student t intervals, with four degrees of freedom when all five seeds are defined. Paired deltas subtract B from A within each seed. Undefined observations are blank and omitted pairwise. The tables give the number of defined seeds, per-seed values or deltas, and win/tie/loss counts. An em dash marks an undefined value in the report or a missing point on an axis. Phase bars are drawn for defined means.

## S1 and S2 comparisons

The S1 pairing CSV gives same-seed deltas for every S1 method pair in each available aggregate window. S2 has separate aggregate and phase summaries. Figure whiskers show seed-level 95% intervals where defined.

S1 seed means for `full512`.

| Method | PAoI penalty (s/task) | Backlog (Mbit) | Worst station backlog (Mbit) | Delay Jain | BS energy (J/station/frame) | BS0 LEO share |
|---|---:|---:|---:|---:|---:|---:|
| LDA_G1 | 4.3598 | 81.833 | 59.295 | 0.88114 | 130.81 | 0.74993 |
| MTD | 4.4628 | 80.353 | 57.027 | 0.87238 | 136.8 | 0.33333 |
| C_trueDPP_b16 | 4.1708 | 62.056 | 37.485 | 0.90293 | 130.4 | 0.95294 |
| LDA_trueDPP | 4.2704 | 68.307 | 47.766 | 0.87877 | 129.09 | 0.59026 |
| ResMLP_hybrid_b16 | 4.541 | 81.898 | 58.212 | 0.85693 | 131.67 | 0.43447 |
| LocalEquiv_hybrid_b16 | 4.6035 | 85.98 | 61.423 | 0.85056 | 131.57 | 0.43392 |
| LocalEquiv_hybrid_b16_onlineSD | 4.6256 | 84.307 | 59.604 | 0.86345 | 132.98 | 0.29422 |
| HierAttn_hybrid_b16 | 4.5988 | 82.899 | 60.724 | 0.85646 | 131.22 | 0.35631 |
| HierAttn_hybrid_b16_onlineSD | 4.3496 | 69.325 | 52.546 | 0.86627 | 128.09 | 0.4543 |

### S1 paired improvements

Each cell gives onlineSD minus the reference, its 95% CI where defined, and the seed counts for wins/ties/losses. Lower PAoI and backlog and higher Jain and BS0 share count as wins for their respective metrics.

| Window | onlineSD | Reference | Δ PAoI (s/task) | Δ Backlog (Mbit) | Δ Delay Jain | Δ BS0 LEO share |
|---|---|---|---:|---:|---:|---:|
| full512 | LocalEquiv_hybrid_b16_onlineSD | LocalEquiv_hybrid_b16 | 0.022024 [-0.1278, 0.17185] (n=5) · 3/0/2 | -1.6723 [-6.9515, 3.6069] (n=5) · 3/0/2 | 0.012889 [0.0061303, 0.019648] (n=5) · 5/0/0 | -0.1397 [-0.26316, -0.016245] (n=5) · 0/0/5 |
| full512 | LocalEquiv_hybrid_b16_onlineSD | LDA_G1 | 0.26576 [0.12507, 0.40644] (n=5) · 0/0/5 | 2.4739 [-2.8208, 7.7686] (n=5) · 2/0/3 | -0.017689 [-0.032729, -0.0026481] (n=5) · 0/0/5 | -0.45571 [-0.63148, -0.27995] (n=5) · 0/0/5 |
| full512 | LocalEquiv_hybrid_b16_onlineSD | C_trueDPP_b16 | 0.45479 [0.31629, 0.59329] (n=5) · 0/0/5 | 22.251 [17.135, 27.367] (n=5) · 0/0/5 | -0.039475 [-0.047514, -0.031436] (n=5) · 0/0/5 | -0.65873 [-0.78383, -0.53362] (n=5) · 0/0/5 |
| full512 | LocalEquiv_hybrid_b16_onlineSD | LDA_trueDPP | 0.35515 [0.18784, 0.52245] (n=5) · 0/0/5 | 16.001 [10.616, 21.385] (n=5) · 0/0/5 | -0.015318 [-0.02738, -0.0032559] (n=5) · 1/0/4 | -0.29604 [-0.49322, -0.098862] (n=5) · 0/0/5 |
| full512 | HierAttn_hybrid_b16_onlineSD | HierAttn_hybrid_b16 | -0.24929 [-0.35101, -0.14757] (n=5) · 5/0/0 | -13.575 [-17.507, -9.6423] (n=5) · 5/0/0 | 0.0098135 [0.0035658, 0.016061] (n=5) · 5/0/0 | 0.097992 [0.051436, 0.14455] (n=5) · 5/0/0 |
| full512 | HierAttn_hybrid_b16_onlineSD | LDA_G1 | -0.010265 [-0.068231, 0.047701] (n=5) · 3/0/2 | -12.508 [-15.053, -9.9635] (n=5) · 5/0/0 | -0.014866 [-0.030038, 0.00030516] (n=5) · 1/0/4 | -0.29562 [-0.55457, -0.036675] (n=5) · 0/0/5 |
| full512 | HierAttn_hybrid_b16_onlineSD | C_trueDPP_b16 | 0.17877 [0.10891, 0.24863] (n=5) · 0/0/5 | 7.2688 [3.5098, 11.028] (n=5) · 0/0/5 | -0.036652 [-0.039377, -0.033928] (n=5) · 0/0/5 | -0.49864 [-0.53634, -0.46093] (n=5) · 0/0/5 |
| full512 | HierAttn_hybrid_b16_onlineSD | LDA_trueDPP | 0.079127 [-0.022756, 0.18101] (n=5) · 1/0/4 | 1.0184 [-4.4514, 6.4881] (n=5) · 1/0/4 | -0.012496 [-0.028881, 0.0038899] (n=5) · 1/0/4 | -0.13596 [-0.40341, 0.1315] (n=5) · 2/0/3 |
| second_half | LocalEquiv_hybrid_b16_onlineSD | LocalEquiv_hybrid_b16 | 0.13149 [-0.19806, 0.46104] (n=5) · 2/0/3 | 2.2893 [-9.5092, 14.088] (n=5) · 3/0/2 | 0.015665 [0.005055, 0.026276] (n=5) · 5/0/0 | -0.18242 [-0.35003, -0.014801] (n=5) · 0/0/5 |
| second_half | LocalEquiv_hybrid_b16_onlineSD | LDA_G1 | 0.37458 [0.065226, 0.68393] (n=5) · 0/0/5 | 5.7992 [-4.569, 16.167] (n=5) · 1/0/4 | -0.014756 [-0.023475, -0.0060379] (n=5) · 0/0/5 | -0.52239 [-0.69161, -0.35316] (n=5) · 0/0/5 |
| second_half | LocalEquiv_hybrid_b16_onlineSD | C_trueDPP_b16 | 0.54808 [0.2461, 0.85007] (n=5) · 0/0/5 | 25.385 [15.278, 35.491] (n=5) · 0/0/5 | -0.034701 [-0.04616, -0.023241] (n=5) · 0/0/5 | -0.69916 [-0.87287, -0.52546] (n=5) · 0/0/5 |
| second_half | LocalEquiv_hybrid_b16_onlineSD | LDA_trueDPP | 0.52603 [0.21741, 0.83465] (n=5) · 0/0/5 | 22.707 [12.785, 32.628] (n=5) · 0/0/5 | -0.020782 [-0.02843, -0.013133] (n=5) · 0/0/5 | -0.40348 [-0.57233, -0.23464] (n=5) · 0/0/5 |
| second_half | HierAttn_hybrid_b16_onlineSD | HierAttn_hybrid_b16 | -0.3458 [-0.48834, -0.20326] (n=5) · 5/0/0 | -18.923 [-25.047, -12.799] (n=5) · 5/0/0 | 0.018582 [0.0083821, 0.028781] (n=5) · 5/0/0 | 0.13437 [0.075972, 0.19276] (n=5) · 5/0/0 |
| second_half | HierAttn_hybrid_b16_onlineSD | LDA_G1 | -0.072692 [-0.14688, 0.0014978] (n=5) · 4/0/1 | -16.801 [-20.736, -12.865] (n=5) · 5/0/0 | -0.010885 [-0.02574, 0.0039699] (n=5) · 2/0/3 | -0.2829 [-0.54209, -0.023705] (n=5) · 0/0/5 |
| second_half | HierAttn_hybrid_b16_onlineSD | C_trueDPP_b16 | 0.10081 [0.011713, 0.18991] (n=5) · 1/0/4 | 2.7847 [-1.4648, 7.0342] (n=5) · 1/0/4 | -0.030829 [-0.034262, -0.027396] (n=5) · 0/0/5 | -0.45968 [-0.49348, -0.42587] (n=5) · 0/0/5 |
| second_half | HierAttn_hybrid_b16_onlineSD | LDA_trueDPP | 0.078763 [0.022477, 0.13505] (n=5) · 0/0/5 | 0.10692 [-3.0476, 3.2614] (n=5) · 2/0/3 | -0.01691 [-0.032327, -0.0014928] (n=5) · 0/0/5 | -0.164 [-0.42531, 0.097321] (n=5) · 1/0/4 |

### S1 station and uplink diagnostics for `full512`

Worst station metrics take the maximum within each seed. The worst station may differ across metrics and seeds. Uplink transmission and current-task computation times are averaged over the same selected tasks. The last column describes the relative size of those measured components.

| Method | Worst station PAoI (s/task) | Worst station backlog (Mbit) | BS energy (J/station/frame) | Transmission (s) | Computation (s) | Transmission share |
|---|---:|---:|---:|---:|---:|---:|
| LDA_G1 | 6.144 [5.789, 6.4991] (n=5) | 59.295 [53.546, 65.044] (n=5) | 130.81 [127.58, 134.03] (n=5) | 0.70276 [0.69974, 0.70579] (n=5) | 2.8645 [2.8022, 2.9269] (n=5) | 0.19703 [0.19382, 0.20024] (n=5) |
| MTD | 6.5015 [6.3972, 6.6057] (n=5) | 57.027 [54.839, 59.215] (n=5) | 136.8 [136.16, 137.43] (n=5) | 0.69168 [0.68905, 0.6943] (n=5) | 2.8292 [2.8165, 2.8419] (n=5) | 0.19645 [0.19527, 0.19764] (n=5) |
| C_trueDPP_b16 | 5.4217 [5.3808, 5.4626] (n=5) | 37.485 [36.374, 38.596] (n=5) | 130.4 [130.18, 130.62] (n=5) | 0.69856 [0.69577, 0.70134] (n=5) | 2.9676 [2.95, 2.9853] (n=5) | 0.19054 [0.18946, 0.19163] (n=5) |
| LDA_trueDPP | 6.1146 [5.8038, 6.4253] (n=5) | 47.766 [42.695, 52.838] (n=5) | 129.09 [125.99, 132.19] (n=5) | 0.69101 [0.68975, 0.69227] (n=5) | 2.8007 [2.7327, 2.8688] (n=5) | 0.19794 [0.1938, 0.20208] (n=5) |
| ResMLP_hybrid_b16 | 6.7426 [6.6566, 6.8286] (n=5) | 58.212 [56.231, 60.193] (n=5) | 131.67 [130.93, 132.42] (n=5) | 0.68368 [0.68075, 0.68662] (n=5) | 2.7355 [2.7062, 2.7649] (n=5) | 0.19996 [0.19865, 0.20127] (n=5) |
| LocalEquiv_hybrid_b16 | 6.9239 [6.6725, 7.1752] (n=5) | 61.423 [57.194, 65.653] (n=5) | 131.57 [130.82, 132.33] (n=5) | 0.68198 [0.67957, 0.6844] (n=5) | 2.6844 [2.6523, 2.7166] (n=5) | 0.2026 [0.20025, 0.20494] (n=5) |
| LocalEquiv_hybrid_b16_onlineSD | 6.7934 [6.6808, 6.906] (n=5) | 59.604 [57.866, 61.342] (n=5) | 132.98 [130.83, 135.12] (n=5) | 0.6916 [0.68439, 0.6988] (n=5) | 2.7788 [2.711, 2.8467] (n=5) | 0.19931 [0.19658, 0.20204] (n=5) |
| HierAttn_hybrid_b16 | 6.8369 [6.6526, 7.0211] (n=5) | 60.724 [58.067, 63.381] (n=5) | 131.22 [130.34, 132.09] (n=5) | 0.69221 [0.68834, 0.69609] (n=5) | 2.7735 [2.7361, 2.811] (n=5) | 0.19974 [0.19842, 0.20105] (n=5) |
| HierAttn_hybrid_b16_onlineSD | 6.4463 [6.3556, 6.537] (n=5) | 52.546 [50.485, 54.608] (n=5) | 128.09 [125.18, 131.01] (n=5) | 0.69538 [0.69365, 0.6971] (n=5) | 2.7941 [2.7414, 2.8468] (n=5) | 0.1993 [0.19631, 0.20229] (n=5) |

S2 seed means of the hotspot LEO share by complete phase.

| Method | A · BS0 | B · BS1 | C · BS2 | D · BS0+BS1 |
|---|---:|---:|---:|---:|
| LDA_G1 | 0.73074 | 0.53016 | 0.055073 | 0.98765 |
| MTD | 0.33333 | 0.33333 | 0.33342 | 0.70298 |
| C_trueDPP_b16 | 0.95792 | 0.50363 | 0.017127 | 1 |
| LDA_trueDPP | 0.49483 | 0.61431 | 0.58337 | 0.98857 |
| ResMLP_hybrid_b16 | 0.44724 | 0.46169 | 0.44409 | 0.93395 |
| LocalEquiv_hybrid_b16 | 0.44264 | 0.46291 | 0.44362 | 0.94935 |
| LocalEquiv_hybrid_b16_onlineSD | 0.41996 | 0.3561 | 0.27482 | 0.91 |
| HierAttn_hybrid_b16 | 0.35845 | 0.35014 | 0.39565 | 0.94396 |
| HierAttn_hybrid_b16_onlineSD | 0.38713 | 0.44926 | 0.46436 | 0.98732 |

### S2 phase behavior

Each phase row gives the lowest observed means across the nine methods and the corresponding LDA_trueDPP values. Rankings use point estimates.

| Phase and hotspot | Lowest PAoI (s/task) | LDA_trueDPP PAoI | Lowest backlog (Mbit) | LDA_trueDPP backlog |
|---|---|---:|---|---:|
| A · BS0 | C_trueDPP_b16 · 4.1622 [4.0981, 4.2263] (n=5) | 4.2838 [4.0997, 4.4679] (n=5) | C_trueDPP_b16 · 61.956 [58.452, 65.459] (n=5) | 69.292 [60.713, 77.871] (n=5) |
| B · BS1 | HierAttn_hybrid_b16_onlineSD · 4.2952 [4.2123, 4.378] (n=5) | 4.3842 [4.1764, 4.5921] (n=5) | HierAttn_hybrid_b16_onlineSD · 65.412 [61.54, 69.284] (n=5) | 72.836 [63.993, 81.679] (n=5) |
| C · BS2 | C_trueDPP_b16 · 4.0469 [3.9437, 4.1502] (n=5) | 4.2798 [4.2119, 4.3476] (n=5) | C_trueDPP_b16 · 60.63 [56.742, 64.519] (n=5) | 66.81 [62.742, 70.878] (n=5) |
| D · BS0+BS1 | HierAttn_hybrid_b16_onlineSD · 4.6174 [4.578, 4.6567] (n=5) | 4.6305 [4.5539, 4.707] (n=5) | HierAttn_hybrid_b16_onlineSD · 69.887 [68.039, 71.736] (n=5) | 76.029 [72.934, 79.125] (n=5) |

The tracking values below compare the first and last 16 frames of each phase. Each cell gives the current hotspot’s LEO share at the end of those two spans, with the number of seeds that assigned any tasks to LEO.

| Tracking method | A · BS0 | B · BS1 | C · BS2 | D · BS0+BS1 |
|---|---:|---:|---:|---:|
| MTD | 0.33333 (n=5) → 0.33333 (n=5) | 0.33333 (n=5) → 0.33333 (n=5) | 0.33333 (n=5) → 0.33333 (n=5) | 0.70965 (n=5) → 0.69738 (n=5) |
| C_trueDPP_b16 | 0.97151 (n=5) → 0.96229 (n=5) | 0.47637 (n=5) → 0.51717 (n=5) | 0.0059958 (n=5) → 0.022367 (n=5) | 1 (n=5) → 1 (n=5) |
| LocalEquiv_hybrid_b16_onlineSD | 0.42556 (n=5) → 0.33155 (n=5) | 0.27405 (n=5) → 0.33258 (n=5) | 0.26488 (n=5) → 0.35984 (n=5) | 0.89335 (n=5) → 0.90434 (n=5) |
| HierAttn_hybrid_b16_onlineSD | 0.36261 (n=5) → 0.36635 (n=5) | 0.49971 (n=5) → 0.43646 (n=5) | 0.50285 (n=5) → 0.49468 (n=5) | 0.93083 (n=5) → 0.99677 (n=5) |
| LDA_trueDPP | 0.52308 (n=5) → 0.4772 (n=5) | 0.59647 (n=5) → 0.64077 (n=5) | 0.54486 (n=5) → 0.65241 (n=5) | 0.99655 (n=5) → 0.98486 (n=5) |

## S1 serial latency

Seed 42 supplies the full `[0,96)` profile prefix for all five methods. Only the 32 frames in `[64,96)` contribute measured latency. Decision timing measures action selection. Endpoint timing measures the complete frame including online training. The rate is the fraction of measured frames at or below 150 ms. Omitted native endpoint or raw DNN timing leaves the corresponding window statistic undefined.

| Method | Decision mean / P95 (ms) | Decision ≤150 ms | Endpoint mean / P95 (ms) | Endpoint ≤150 ms | DNN forward mean / P95 (ms) |
|---|---:|---:|---:|---:|---:|
| LocalEquiv_hybrid_b16_onlineSD | 116.94 / 146.24 | 96.9% | 120.99 / 152.91 | 90.6% | 3.2061 / 3.586 |
| HierAttn_hybrid_b16_onlineSD | 148.92 / 165.23 | 43.8% | 153.11 / 178.17 | 31.2% | 3.4328 / 3.7619 |
| ResMLP_hybrid_b16 | 132.4 / 164.97 | 78.1% | 134.65 / 167.22 | 75.0% | 3.0259 / 3.2197 |
| C_trueDPP_b16 | 381.35 / 459.09 | 0.0% | 383.39 / 461.08 | 0.0% | 0 / 0 |
| LDA_trueDPP | 114.45 / 150.43 | 93.8% | 118.1 / 155.58 | 87.5% | — / — |

## S3 adaptation during the RF pass

The first decision that can reflect adaptation is the decision after the first completed online update. The timing rows give the first observed route change, update events, optimizer steps, and training milliseconds amortized over the pass or whole run. Archived native timing stays on its original measurement scale.

RF pass seed means and intervals for all methods.

| Method | PAoI penalty (s/task) | Backlog (Mbit) | Decision (ms/frame) | End-to-end (ms/frame) |
|---|---:|---:|---:|---:|
| LDA_G1 | 4.6165 [4.3701, 4.8629] (n=5) | 78.991 [70.915, 87.066] (n=5) | 958.22 [836.23, 1080.2] (n=5) | 1026.5 [904.06, 1148.8] (n=5) |
| MTD | 3.8894 [3.6564, 4.1225] (n=5) | 48.313 [39.778, 56.849] (n=5) | 67.3 [60.186, 74.415] (n=5) | 136.03 [121.9, 150.16] (n=5) |
| C_trueDPP_b16 | 3.9368 [3.4582, 4.4154] (n=5) | 45.399 [30.231, 60.566] (n=5) | 441.69 [418.22, 465.17] (n=5) | 510.91 [483.71, 538.11] (n=5) |
| LDA_trueDPP | 3.1299 [2.7953, 3.4644] (n=5) | 17.01 [6.0818, 27.938] (n=5) | 879.5 [795.96, 963.05] (n=5) | 949.35 [867.28, 1031.4] (n=5) |
| HierAttn_hybrid_b16 | 3.6773 [3.3461, 4.0084] (n=5) | 33.137 [23.406, 42.868] (n=5) | 147.2 [137.64, 156.75] (n=5) | 200.64 [191.04, 210.24] (n=5) |
| ResMLP_hybrid_b16 | 3.6919 [3.0511, 4.3328] (n=5) | 40.304 [19.011, 61.596] (n=5) | 140.17 [136.26, 144.08] (n=5) | 189.36 [185.3, 193.42] (n=5) |
| ResMLP_hybrid_b16_fastSD | 3.5658 [3.0504, 4.0813] (n=5) | 36.541 [19.836, 53.245] (n=5) | 142.03 [138.62, 145.43] (n=5) | 196.79 [193.56, 200.03] (n=5) |
| LocalEquiv_hybrid_b16 | 3.3822 [2.8002, 3.9643] (n=5) | 26.749 [7.671, 45.827] (n=5) | 138.14 [135.99, 140.29] (n=5) | 187.38 [185.15, 189.62] (n=5) |
| LocalEquiv_hybrid_b16_fastSD | 3.7853 [3.595, 3.9757] (n=5) | 40.499 [34.334, 46.664] (n=5) | 141.05 [137.07, 145.03] (n=5) | 195.51 [191.42, 199.59] (n=5) |
| HierAttn_hybrid_b16_fastSD | 3.7132 [3.2953, 4.131] (n=5) | 34.064 [21.402, 46.725] (n=5) | 146.56 [137.3, 155.82] (n=5) | 202.39 [194.9, 209.88] (n=5) |

The paired gaps below subtract LDA_trueDPP from each architecture’s frozen and fastSD results on the same seeds. Negative gaps favor the architecture on the displayed metrics. Cells include wins/ties/losses.

| Architecture treatment | Δ PAoI vs LDA_trueDPP (s/task) | Δ Backlog vs LDA_trueDPP (Mbit) |
|---|---:|---:|
| ResMLP_hybrid_b16 | 0.56207 [0.005807, 1.1183] (n=5) · 1/0/4 | 23.294 [4.3923, 42.195] (n=5) · 1/0/4 |
| ResMLP_hybrid_b16_fastSD | 0.43597 [0.014912, 0.85702] (n=5) · 1/0/4 | 19.531 [5.9164, 33.145] (n=5) · 0/0/5 |
| LocalEquiv_hybrid_b16 | 0.25234 [-0.6539, 1.1586] (n=5) · 2/0/3 | 9.7391 [-19.998, 39.476] (n=5) · 2/0/3 |
| LocalEquiv_hybrid_b16_fastSD | 0.65546 [0.20098, 1.1099] (n=5) · 0/0/5 | 23.489 [8.1037, 38.874] (n=5) · 0/0/5 |
| HierAttn_hybrid_b16 | 0.54739 [0.055775, 1.039] (n=5) · 0/0/5 | 16.127 [0.63147, 31.622] (n=5) · 0/0/5 |
| HierAttn_hybrid_b16_fastSD | 0.58328 [0.15707, 1.0095] (n=5) · 0/0/5 | 17.054 [3.9812, 30.126] (n=5) · 0/0/5 |

| fastSD | Frozen control | Metric | Paired delta [95% CI] | Wins / ties / losses |
|---|---|---|---:|---:|
| ResMLP_hybrid_b16_fastSD | ResMLP_hybrid_b16 | Mean task PAoI penalty (s/task) | -0.1261 [-0.46651, 0.21431] (n=5) | 3 / 0 / 2 |
| ResMLP_hybrid_b16_fastSD | ResMLP_hybrid_b16 | Pooled task penalty P95 (s) | -0.0048457 [-0.21416, 0.20447] (n=5) | 3 / 0 / 2 |
| ResMLP_hybrid_b16_fastSD | ResMLP_hybrid_b16 | Mean network backlog (Mbit) | -3.7631 [-14.961, 7.4344] (n=5) | 3 / 0 / 2 |
| ResMLP_hybrid_b16_fastSD | ResMLP_hybrid_b16 | Mean BS energy (J/station/frame) | -8.7815 [-37.276, 19.713] (n=5) | 3 / 0 / 2 |
| ResMLP_hybrid_b16_fastSD | ResMLP_hybrid_b16 | Mean decision time (ms/frame) | 1.8609 [-1.1533, 4.8751] (n=5) | 1 / 0 / 4 |
| ResMLP_hybrid_b16_fastSD | ResMLP_hybrid_b16 | Mean end-to-end time (ms/frame) | 7.4291 [4.3773, 10.481] (n=5) | 0 / 0 / 5 |
| LocalEquiv_hybrid_b16_fastSD | LocalEquiv_hybrid_b16 | Mean task PAoI penalty (s/task) | 0.40312 [-0.13116, 0.9374] (n=5) | 1 / 0 / 4 |
| LocalEquiv_hybrid_b16_fastSD | LocalEquiv_hybrid_b16 | Pooled task penalty P95 (s) | 0.74415 [-0.3506, 1.8389] (n=5) | 0 / 0 / 5 |
| LocalEquiv_hybrid_b16_fastSD | LocalEquiv_hybrid_b16 | Mean network backlog (Mbit) | 13.75 [-3.137, 30.637] (n=5) | 1 / 0 / 4 |
| LocalEquiv_hybrid_b16_fastSD | LocalEquiv_hybrid_b16 | Mean BS energy (J/station/frame) | 26.434 [-11.4, 64.267] (n=5) | 1 / 0 / 4 |
| LocalEquiv_hybrid_b16_fastSD | LocalEquiv_hybrid_b16 | Mean decision time (ms/frame) | 2.9132 [0.26672, 5.5597] (n=5) | 0 / 0 / 5 |
| LocalEquiv_hybrid_b16_fastSD | LocalEquiv_hybrid_b16 | Mean end-to-end time (ms/frame) | 8.1219 [5.234, 11.01] (n=5) | 0 / 0 / 5 |
| HierAttn_hybrid_b16_fastSD | HierAttn_hybrid_b16 | Mean task PAoI penalty (s/task) | 0.035882 [-0.19561, 0.26738] (n=5) | 3 / 0 / 2 |
| HierAttn_hybrid_b16_fastSD | HierAttn_hybrid_b16 | Pooled task penalty P95 (s) | 0.013323 [-0.20263, 0.22927] (n=5) | 2 / 0 / 3 |
| HierAttn_hybrid_b16_fastSD | HierAttn_hybrid_b16 | Mean network backlog (Mbit) | 0.92697 [-6.7222, 8.5761] (n=5) | 3 / 0 / 2 |
| HierAttn_hybrid_b16_fastSD | HierAttn_hybrid_b16 | Mean BS energy (J/station/frame) | 3.4228 [-10.735, 17.581] (n=5) | 2 / 0 / 3 |
| HierAttn_hybrid_b16_fastSD | HierAttn_hybrid_b16 | Mean decision time (ms/frame) | -0.63846 [-4.5555, 3.2786] (n=5) | 2 / 0 / 3 |
| HierAttn_hybrid_b16_fastSD | HierAttn_hybrid_b16 | Mean end-to-end time (ms/frame) | 1.7438 [-2.2771, 5.7648] (n=5) | 1 / 0 / 4 |

| fastSD | Seed | Updates / steps | Training ms per pass / whole frame |
|---|---:|---:|---:|
| ResMLP_hybrid_b16_fastSD | 42 | 15 / 15 | 4.4628 / 2.5801 |
| LocalEquiv_hybrid_b16_fastSD | 42 | 15 / 15 | 4.3423 / 2.5104 |
| HierAttn_hybrid_b16_fastSD | 42 | 15 / 15 | 4.5969 / 2.6576 |
| ResMLP_hybrid_b16_fastSD | 123 | 15 / 15 | 4.3066 / 2.4897 |
| LocalEquiv_hybrid_b16_fastSD | 123 | 15 / 15 | 3.8626 / 2.2331 |
| HierAttn_hybrid_b16_fastSD | 123 | 15 / 15 | 4.5235 / 2.6151 |
| ResMLP_hybrid_b16_fastSD | 456 | 15 / 15 | 4.6858 / 2.709 |
| LocalEquiv_hybrid_b16_fastSD | 456 | 15 / 15 | 4.324 / 2.4998 |
| HierAttn_hybrid_b16_fastSD | 456 | 15 / 15 | 4.5563 / 2.6341 |
| ResMLP_hybrid_b16_fastSD | 789 | 15 / 15 | 4.6416 / 2.6834 |
| LocalEquiv_hybrid_b16_fastSD | 789 | 15 / 15 | 4.2688 / 2.4679 |
| HierAttn_hybrid_b16_fastSD | 789 | 15 / 15 | 4.0531 / 2.3432 |
| ResMLP_hybrid_b16_fastSD | 1000 | 15 / 15 | 4.002 / 2.3137 |
| LocalEquiv_hybrid_b16_fastSD | 1000 | 15 / 15 | 3.7836 / 2.1874 |
| HierAttn_hybrid_b16_fastSD | 1000 | 15 / 15 | 4.3891 / 2.5375 |

## Provenance

The run manifest provides the archived source receipts, matched-seed checkpoints, and input evidence. The reporting layer checks common frame hashes for every scenario/seed.
- `identity_sha256` · `"4fb0689103479875ef914a7141a84d1f53a85d975071fe952eadc24fa6a71c95"`

## Direct artifacts

- [s1_asymmetric_summary.csv](s1_asymmetric_summary.csv)
- [s1_pair_differences.csv](s1_pair_differences.csv)
- [s2_tidal_summary.csv](s2_tidal_summary.csv)
- [s2_tidal_phases.csv](s2_tidal_phases.csv)
- [s3_rf_fastsd_summary.csv](s3_rf_fastsd_summary.csv)
- [s1_serial_latency.csv](s1_serial_latency.csv)
- [s1_asymmetric_comparison PNG](s1_asymmetric_comparison.png) · [s1_asymmetric_comparison PDF](s1_asymmetric_comparison.pdf)
- [s2_tidal_tracking PNG](s2_tidal_tracking.png) · [s2_tidal_tracking PDF](s2_tidal_tracking.pdf)
- [s2_tidal_phase_bars PNG](s2_tidal_phase_bars.png) · [s2_tidal_phase_bars PDF](s2_tidal_phase_bars.pdf)
- [s3_rf_fastsd_comparison PNG](s3_rf_fastsd_comparison.png) · [s3_rf_fastsd_comparison PDF](s3_rf_fastsd_comparison.pdf)
