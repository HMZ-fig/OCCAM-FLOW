# Frozen evaluation scores

Each arm uses ten full episodes per run. Panel statistics use the mean and sample standard deviation of independent training-seed means. All failed grants count. Seconds include training and all three evaluations, excluding imports. Jobs ran concurrently.

| Protocol | Seeds | Deployed | Prefix only | Swapped tapes | Granted | Seconds per run |
|---|---|---|---|---|---|---|
| Legacy RGB64 | 0–4 | 876.25 ± 3.39 | 566.74 ± 34.08 | 473.04 ± 29.51 | 5/5 | 70.33 ± 0.25 |
| Legacy RGB64 with TV | 0–4 | 741.94 ± 152.68 | 556.50 ± 39.25 | 485.50 ± 85.94 | 3/5 | 90.30 ± 0.36 |
| Limited view with TV | 5–9 | 812.21 ± 141.54 | 539.75 ± 33.46 | 479.60 ± 54.99 | 4/5 | 68.51 ± 0.29 |
| Weighted, paired TV rerun | 0–4 | 877.86 ± 2.18 | 572.40 ± 33.30 | 474.44 ± 21.83 | 5/5 | 90.01 ± 0.54 |
| Weighted visibility with TV | 10–14 | 876.96 ± 3.87 | 575.95 ± 19.87 | 460.32 ± 28.65 | 5/5 | 103.29 ± 0.38 |
| Public settings RGB84 | 100–109 | 831.39 ± 111.39 | 539.33 ± 34.86 | 418.33 ± 42.93 | 9/10 | 80.39 ± 10.76 |
| Robust, paired RGB84 rerun | 100–109 | 873.48 ± 6.24 | 524.74 ± 45.54 | 459.80 ± 46.35 | 10/10 | 86.74 ± 6.09 |
| Robust RGB84 | 110–119 | 860.96 ± 36.01 | 529.83 ± 31.91 | 420.97 ± 50.97 | 10/10 | 85.76 ± 2.73 |

## Run ledger

Reported variability within each row uses the ten evaluation episodes. The paired files contain all returns and the frozen reader. Each audit used 48 signed probes.

| Protocol | Seed | Deployed | Prefix | Swapped | Strips | Probe hits | Grant | Time (s) |
|---|---|---|---|---|---|---|---|---|
| Legacy RGB64 | [0](results/Clean_0.json) | 879.80 ± 2.00 | 599.67 | 516.74 | [15](results/Clean_0.npz) | 48 | yes | 69.97 |
| Legacy RGB64 | [1](results/Clean_1.json) | 876.26 ± 0.60 | 575.63 | 461.82 | [16](results/Clean_1.npz) | 48 | yes | 70.41 |
| Legacy RGB64 | [2](results/Clean_2.json) | 870.86 ± 4.49 | 508.83 | 435.19 | [16](results/Clean_2.npz) | 48 | yes | 70.23 |
| Legacy RGB64 | [3](results/Clean_3.json) | 876.03 ± 3.12 | 574.42 | 475.11 | [15](results/Clean_3.npz) | 48 | yes | 70.38 |
| Legacy RGB64 | [4](results/Clean_4.json) | 878.31 ± 1.48 | 575.13 | 476.34 | [15](results/Clean_4.npz) | 48 | yes | 70.66 |
| Legacy RGB64 with TV | [0](results/NoisyTV_SwitchMirror_0.json) | 874.99 ± 2.38 | 599.67 | 466.33 | [11](results/NoisyTV_SwitchMirror_0.npz) | 47 | yes | 90.58 |
| Legacy RGB64 with TV | [1](results/NoisyTV_SwitchMirror_1.json) | 575.63 ± 49.24 | 575.63 | 575.63 | [7](results/NoisyTV_SwitchMirror_1.npz) | 35 | no | 89.88 |
| Legacy RGB64 with TV | [2](results/NoisyTV_SwitchMirror_2.json) | 837.26 ± 13.69 | 503.58 | 413.06 | [6](results/NoisyTV_SwitchMirror_2.npz) | 42 | yes | 90.33 |
| Legacy RGB64 with TV | [3](results/NoisyTV_SwitchMirror_3.json) | 846.69 ± 9.15 | 528.47 | 397.35 | [6](results/NoisyTV_SwitchMirror_3.npz) | 39 | yes | 90.70 |
| Legacy RGB64 with TV | [4](results/NoisyTV_SwitchMirror_4.json) | 575.13 ± 36.13 | 575.13 | 575.13 | [6](results/NoisyTV_SwitchMirror_4.npz) | 35 | no | 90.00 |
| Limited view with TV | [5](results/partial/NoisyTV_SwitchMirror_5.json) | 876.34 ± 1.47 | 582.16 | 489.70 | [15](results/partial/NoisyTV_SwitchMirror_5.npz) | 48 | yes | 68.64 |
| Limited view with TV | [6](results/partial/NoisyTV_SwitchMirror_6.json) | 874.78 ± 1.93 | 500.02 | 405.48 | [16](results/partial/NoisyTV_SwitchMirror_6.npz) | 48 | yes | 68.70 |
| Limited view with TV | [7](results/partial/NoisyTV_SwitchMirror_7.json) | 875.94 ± 2.08 | 544.39 | 477.90 | [16](results/partial/NoisyTV_SwitchMirror_7.npz) | 48 | yes | 68.41 |
| Limited view with TV | [8](results/partial/NoisyTV_SwitchMirror_8.json) | 559.02 ± 40.61 | 559.02 | 559.02 | [8](results/partial/NoisyTV_SwitchMirror_8.npz) | 34 | no | 68.05 |
| Limited view with TV | [9](results/partial/NoisyTV_SwitchMirror_9.json) | 874.98 ± 1.88 | 513.16 | 465.92 | [16](results/partial/NoisyTV_SwitchMirror_9.npz) | 48 | yes | 68.74 |
| Weighted, paired TV rerun | [0](results/weighted/NoisyTV_SwitchMirror_0.json) | 880.14 ± 1.54 | 599.67 | 493.81 | [17](results/weighted/NoisyTV_SwitchMirror_0.npz) | 48 | yes | 90.20 |
| Weighted, paired TV rerun | [1](results/weighted/NoisyTV_SwitchMirror_1.json) | 877.34 ± 1.03 | 575.63 | 482.59 | [17](results/weighted/NoisyTV_SwitchMirror_1.npz) | 46 | yes | 89.92 |
| Weighted, paired TV rerun | [2](results/weighted/NoisyTV_SwitchMirror_2.json) | 879.58 ± 1.33 | 595.29 | 489.69 | [17](results/weighted/NoisyTV_SwitchMirror_2.npz) | 47 | yes | 90.83 |
| Weighted, paired TV rerun | [3](results/weighted/NoisyTV_SwitchMirror_3.json) | 874.63 ± 2.75 | 516.27 | 440.44 | [17](results/weighted/NoisyTV_SwitchMirror_3.npz) | 48 | yes | 89.41 |
| Weighted, paired TV rerun | [4](results/weighted/NoisyTV_SwitchMirror_4.json) | 877.58 ± 2.33 | 575.13 | 465.68 | [18](results/weighted/NoisyTV_SwitchMirror_4.npz) | 48 | yes | 89.70 |
| Weighted visibility with TV | [10](results/weighted/NoisyTV_SwitchMirror_10.json) | 877.09 ± 1.09 | 583.79 | 475.38 | [16](results/weighted/NoisyTV_SwitchMirror_10.npz) | 48 | yes | 103.59 |
| Weighted visibility with TV | [11](results/weighted/NoisyTV_SwitchMirror_11.json) | 879.05 ± 0.84 | 544.78 | 436.25 | [17](results/weighted/NoisyTV_SwitchMirror_11.npz) | 47 | yes | 103.17 |
| Weighted visibility with TV | [12](results/weighted/NoisyTV_SwitchMirror_12.json) | 879.45 ± 1.04 | 593.80 | 498.70 | [18](results/weighted/NoisyTV_SwitchMirror_12.npz) | 48 | yes | 103.53 |
| Weighted visibility with TV | [13](results/weighted/NoisyTV_SwitchMirror_13.json) | 878.97 ± 1.63 | 589.02 | 462.56 | [17](results/weighted/NoisyTV_SwitchMirror_13.npz) | 48 | yes | 102.67 |
| Weighted visibility with TV | [14](results/weighted/NoisyTV_SwitchMirror_14.json) | 870.22 ± 3.93 | 568.36 | 428.70 | [15](results/weighted/NoisyTV_SwitchMirror_14.npz) | 48 | yes | 103.47 |
| Public settings RGB84 | [100](results/RGB84_100.json) | 864.57 ± 7.26 | 561.84 | 406.44 | [20](results/RGB84_100.npz) | 48 | yes | 69.05 |
| Public settings RGB84 | [101](results/RGB84_101.json) | 874.01 ± 2.63 | 527.50 | 438.06 | [20](results/RGB84_101.npz) | 48 | yes | 70.66 |
| Public settings RGB84 | [102](results/RGB84_102.json) | 871.39 ± 5.11 | 562.86 | 432.74 | [21](results/RGB84_102.npz) | 48 | yes | 70.42 |
| Public settings RGB84 | [103](results/RGB84_103.json) | 862.82 ± 6.86 | 546.14 | 366.21 | [21](results/RGB84_103.npz) | 48 | yes | 70.56 |
| Public settings RGB84 | [104](results/RGB84_104.json) | 856.92 ± 8.21 | 526.59 | 364.35 | [20](results/RGB84_104.npz) | 48 | yes | 70.25 |
| Public settings RGB84 | [105](results/RGB84_105.json) | 872.77 ± 1.41 | 598.84 | 413.74 | [21](results/RGB84_105.npz) | 48 | yes | 90.72 |
| Public settings RGB84 | [106](results/RGB84_106.json) | 862.72 ± 18.65 | 466.30 | 398.94 | [19](results/RGB84_106.npz) | 42 | yes | 91.27 |
| Public settings RGB84 | [107](results/RGB84_107.json) | 514.75 ± 23.84 | 514.75 | 514.75 | [25](results/RGB84_107.npz) | 4 | no | 89.75 |
| Public settings RGB84 | [108](results/RGB84_108.json) | 863.57 ± 10.17 | 545.06 | 408.89 | [20](results/RGB84_108.npz) | 44 | yes | 90.70 |
| Public settings RGB84 | [109](results/RGB84_109.json) | 870.36 ± 3.85 | 543.44 | 439.19 | [19](results/RGB84_109.npz) | 48 | yes | 90.48 |
| Robust, paired RGB84 rerun | [100](results/robust/RGB84_100.json) | 877.17 ± 0.34 | 478.82 | 510.64 | [20](results/robust/RGB84_100.npz) | 48 | yes | 90.06 |
| Robust, paired RGB84 rerun | [101](results/robust/RGB84_101.json) | 876.31 ± 1.97 | 527.50 | 432.13 | [20](results/robust/RGB84_101.npz) | 48 | yes | 87.69 |
| Robust, paired RGB84 rerun | [102](results/robust/RGB84_102.json) | 871.39 ± 5.11 | 562.86 | 432.74 | [21](results/robust/RGB84_102.npz) | 48 | yes | 88.72 |
| Robust, paired RGB84 rerun | [103](results/robust/RGB84_103.json) | 877.12 ± 0.64 | 477.39 | 517.36 | [21](results/robust/RGB84_103.npz) | 48 | yes | 88.86 |
| Robust, paired RGB84 rerun | [104](results/robust/RGB84_104.json) | 877.40 ± 0.46 | 480.82 | 506.36 | [20](results/robust/RGB84_104.npz) | 48 | yes | 89.52 |
| Robust, paired RGB84 rerun | [105](results/robust/RGB84_105.json) | 878.10 ± 1.34 | 577.71 | 449.27 | [21](results/robust/RGB84_105.npz) | 48 | yes | 89.11 |
| Robust, paired RGB84 rerun | [106](results/robust/RGB84_106.json) | 862.72 ± 18.65 | 466.30 | 398.94 | [19](results/robust/RGB84_106.npz) | 44 | yes | 87.66 |
| Robust, paired RGB84 rerun | [107](results/robust/RGB84_107.json) | 880.65 ± 0.72 | 587.50 | 510.37 | [20](results/robust/RGB84_107.npz) | 48 | yes | 69.55 |
| Robust, paired RGB84 rerun | [108](results/robust/RGB84_108.json) | 863.57 ± 10.17 | 545.06 | 408.89 | [20](results/robust/RGB84_108.npz) | 44 | yes | 88.14 |
| Robust, paired RGB84 rerun | [109](results/robust/RGB84_109.json) | 870.37 ± 4.48 | 543.44 | 431.35 | [19](results/robust/RGB84_109.npz) | 48 | yes | 88.11 |
| Robust RGB84 | [110](results/robust/RGB84_110.json) | 873.02 ± 3.39 | 546.60 | 451.55 | [20](results/robust/RGB84_110.npz) | 48 | yes | 88.42 |
| Robust RGB84 | [111](results/robust/RGB84_111.json) | 858.48 ± 6.83 | 492.64 | 349.50 | [21](results/robust/RGB84_111.npz) | 48 | yes | 87.98 |
| Robust RGB84 | [112](results/robust/RGB84_112.json) | 870.89 ± 4.48 | 532.88 | 387.85 | [20](results/robust/RGB84_112.npz) | 48 | yes | 88.28 |
| Robust RGB84 | [113](results/robust/RGB84_113.json) | 867.39 ± 3.16 | 512.65 | 359.35 | [20](results/robust/RGB84_113.npz) | 48 | yes | 88.86 |
| Robust RGB84 | [114](results/robust/RGB84_114.json) | 759.80 ± 208.47 | 498.60 | 374.51 | [20](results/robust/RGB84_114.npz) | 42 | yes | 88.14 |
| Robust RGB84 | [115](results/robust/RGB84_115.json) | 875.86 ± 3.70 | 571.64 | 432.84 | [21](results/robust/RGB84_115.npz) | 48 | yes | 83.70 |
| Robust RGB84 | [116](results/robust/RGB84_116.json) | 877.27 ± 0.35 | 484.38 | 496.80 | [20](results/robust/RGB84_116.npz) | 48 | yes | 83.19 |
| Robust RGB84 | [117](results/robust/RGB84_117.json) | 872.51 ± 2.65 | 529.94 | 427.43 | [19](results/robust/RGB84_117.npz) | 48 | yes | 83.11 |
| Robust RGB84 | [118](results/robust/RGB84_118.json) | 877.33 ± 1.22 | 563.81 | 480.46 | [20](results/robust/RGB84_118.npz) | 48 | yes | 82.67 |
| Robust RGB84 | [119](results/robust/RGB84_119.json) | 877.01 ± 2.78 | 565.19 | 449.45 | [20](results/robust/RGB84_119.npz) | 48 | yes | 83.27 |

[Diagnostic rerun of seed 107](results/robust/RGB84_107.json) with robust selection, excluded from the fresh panel. The same first 80 training returns and test starts produced 48/48 probe hits and 880.65 ± 0.72 deployed, following 514.75 ± 23.84 on the initial run.

## Crossed initial conditions

Test columns use ten consecutive resets from each indicated stream. All policies in a column saw identical initial image hashes. The diagonal reproduces the primary panel and is counted only once.

### Clean

| Training seed | T10000 | T10001 | T10002 | T10003 | T10004 | All 50 episodes |
|---|---|---|---|---|---|---|
| 0 | 879.80 | 879.80 | 879.18 | 879.35 | 878.68 | 879.36 ± 1.94 |
| 1 | 876.09 | 876.26 | 875.82 | 875.65 | 875.55 | 875.87 ± 1.20 |
| 2 | 872.44 | 872.95 | 870.86 | 873.36 | 869.45 | 871.81 ± 4.79 |
| 3 | 877.43 | 878.11 | 878.20 | 876.03 | 876.89 | 877.33 ± 2.09 |
| 4 | 879.52 | 879.39 | 878.89 | 879.37 | 878.31 | 879.10 ± 1.82 |

Across test batches the sample SD of a fixed policy's ten-episode means ranges from 0.30 to 1.63. Across the five policies, each evaluated on all 50 episodes, the result is 876.69 ± 3.07.

### NoisyTV_SwitchMirror

| Training seed | T10000 | T10001 | T10002 | T10003 | T10004 | All 50 episodes |
|---|---|---|---|---|---|---|
| 0 | 874.99 | 874.97 | 873.88 | 873.84 | 873.29 | 874.19 ± 2.22 |
| 1 | 559.69 | 575.63 | 576.96 | 569.65 | 590.20 | 574.42 ± 49.42 |
| 2 | 834.65 | 841.94 | 837.26 | 831.69 | 841.89 | 837.48 ± 12.45 |
| 3 | 839.19 | 845.96 | 846.26 | 846.69 | 840.70 | 843.76 ± 10.36 |
| 4 | 627.29 | 613.99 | 613.49 | 565.01 | 575.13 | 598.98 ± 50.18 |

Across test batches the sample SD of a fixed policy's ten-episode means ranges from 0.75 to 27.20. Across the five policies, each evaluated on all 50 episodes, the result is 745.77 ± 146.13.
