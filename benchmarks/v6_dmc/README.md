# Cartpole swing-up from pixels

[Full results and paired seed grids](RESULTS.md) · [Training runner](run.py) · [Policy](policy.py) · [Integer predictor](reader.py) · [Raw runs and frozen policies](results/)

The strongest evidence for feedback comes from the original RGB64 task. At 100,000 simulator ticks, five independently trained policies scored **876.25 ± 3.39**. Replaying the same complete commands on different starts scored **473.04 ± 29.51**. With the TV and intermittent action mirror, a visibility adjustment gave **876.96 ± 3.87** on five new seeds. The RGB84 test at a slower control rate exposed larger failures. Its revised ten-seed result was **860.96 ± 36.01**.

These are local control experiments on one task. We use the integer evidence arithmetic in [OCCAM-FLOW v6.0](../../versions/v6.0/README.md) with a new visual estimator and controller. The released binary one-step learner has no image port. This experiment does not test its full online growth, transfer, memory, reversible execution or grant protocol.

## Comparisons

| Evaluation | Training budget | Return | What differs |
|---|---:|---:|---|
| [v5.5 int4](../../versions/v5.5/results/summary_v55_cartpole_250k_ar4_frz60k_utd075_s0.json) | 250k | 785.13 | Same RGB64 harness and four-tick commands. One training seed |
| [v5.6 TV policy-only int4](../../versions/v5.6/results/summary_E1_cartpole_ntv_v56_250k_ar4_s0.json) | 250k | 510.32 | One training seed. Final floating-point evaluation was 501.57 |
| [RAD, DrQ and PSRL, Table 2](https://openaccess.thecvf.com/content/CVPR2023/papers/Choi_Local-Guided_Global_Paired_Similarity_Representation_for_Visual_Reinforcement_Learning_CVPR_2023_paper.pdf#page=7) | 100k as reported | 828 ± 27, 759 ± 92, 849 ± 63 | Published results, ten seeds for PSRL |
| This RGB84 controller, original | 100k | 831.39 ± 111.39 | Seeds 100–109, one failed grant |
| This RGB84 controller, revised | 100k | 873.48 ± 6.24 | Same seeds used to diagnose the failure |
| **This RGB84 controller, revised** | **100k** | **860.96 ± 36.01** | **New seeds 110–119, all runs retained** |
| [PSRL at larger budget, Table 2](https://openaccess.thecvf.com/content/CVPR2023/papers/Choi_Local-Guided_Global_Paired_Similarity_Representation_for_Visual_Reinforcement_Learning_CVPR_2023_paper.pdf#page=7) | 500k as reported | 895 ± 39 | Higher reported mean |
| [OG-SPR preprint, Table 4](https://arxiv.org/pdf/2608.05989#page=15) | 1M frames | 878 [871, 883] | Repeat 2. Brackets denote a bootstrap 95% interval |

The RGB84 run matches the [PSRL supplement](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Choi_Local-Guided_Global_Paired_CVPR_2023_supplemental.pdf#page=2) on image size, repeat 8, and ten evaluation episodes. Three consecutive frames cover the feedback lag. The training run uses exactly 12,500 decisions and 100,000 simulator ticks. We did not rerun PSRL, establish an identical software stack, or independently verify every paper's step counter. The published numbers are contextual. The fresh difference of 11.96 points from PSRL is roughly one standard error of our own mean, before accounting for uncertainty in PSRL. A SOTA ranking would require stronger evidence.

## Which randomness matters?

A training seed changes the initial states, program search order, excitation, and audit tape. Evaluation resets draw new initial offsets and velocities from the same environment. The noisy wrapper also redraws its tiles. The transition law and task stay fixed. Each policy was frozen before its test stream. The five-by-five [crossed evaluation](RESULTS.md#crossed-initial-conditions) contains ten episodes per cell. The same ten initial RGB hashes were required down each column.

* **Clean.** A fixed model had a sample standard deviation of 0.30 to 1.63 across five batch means. The five model means over all 50 starts had a standard deviation of 3.07. Replacing the whole command tape with that from the previous evaluation episode, cyclically, cost 403.21 points in the main panel. The prefix-only control simply idles after the chosen program.
* **Partial visibility.** Training seeds 1 and 4 kept only seven and six rows. Each recovered 35 of 48 probe signs and fell just below the unchanged 36-hit threshold. Both deployed their prefix alone. Their low scores persisted across test streams. With visibility weighting they recovered 46 and 48 signs and scored 877.34 and 877.58. On seeds 0–4 the revised mean was 877.86 ± 2.18, compared with 741.94 ± 152.68 originally. The first 80 training returns and all test-start hashes matched within each pair.
* **RGB84.** Seed 107 admitted a mixed set of 25 strips. There were 42 missing probe endpoints. With the robust reader the same first 80 training returns gave 20 strips, 48/48 hits and 880.65 instead of 514.75. This revision includes both a mass filter and missing-observation handling. Seed 114 still scored only 759.80 on new starts, including returns of 294.75 and 445.70. Passing the local probe test does not guarantee safe capture of every trajectory.

## What the controller learns

The three design hypotheses are local recurrence of visual responses, a low-rank predictive deviation from common motion, and a useful feedback regime reachable by a short command program. All three can fail. The controller has strong priors for a fixed camera, coherent horizontal image changes, a symmetric scalar control, and two local modes. It uses a hand-designed ordinal image reader. These results apply to this specialized visual reader and local controller. End-to-end PB-GCFA remains untested here.

1. **56 episodes** search alternating balanced run lengths, quantized to sixteenths of a base command. The only actuator receives signed integers from −64 to 64. The objective uses the supplied training returns during the program and the following 12 base intervals. Program trials finish at idle.
2. **24 episodes** collect signed runs with randomized suffixes and fresh resets. Estimate a per-pixel median reference and keep tokens whose exact reference recurs on at least 40% of sampled frames. The reader computes the median cumulative absolute RGB change along each row. It uses no object labels, simulator state, color classes, moments or hand-coded equations of motion. Training service grades select reliable rows and a typical response mass. Signed runs estimate a common reference. Fit a shared displacement mode and the leading residual mode by integer power iteration.
3. **12 episodes** select a prefix with feedback. The local model predicts the second time difference of the modes from differential motion and command history, with the common mode removed from the acceleration regression. The horizon is three commands at repeat 4 and two at repeat 8. Fraction-free regression and a 30-stage fixed-point Riccati recursion produce the feedback gain. The controller evaluates the resulting Q18 feedback law on each observation and clips the command to the legal input range. Test-time control needs only the frozen reader, the prefix, recent commands and observations, and the distilled gain.
4. **8 episodes** independently audit the final candidate. Six times per episode, compute the second mode's no-pulse forecast and signed displacement before drawing a new probe sign. Apply the pulse for one model horizon. A missing endpoint or wrong sign loses the bet. [v6.0 wealth arithmetic](../../versions/v6.0/l2a.py) multiplies the lower capital bound by 3/2 per hit and 1/2 otherwise. Activate feedback only at a final wealth ratio of at least 256. We count every rejected run. At 48 probes, 36 hits suffice. This one test targets conditional sign recovery under independent fair draws. Seeded tapes support replay. They provide no cryptographic independence, global certification, or protection against a causal-looking visual echo.

All four phases run to the standard episode boundary. Unused RGB84 tail frames are skipped while actions and simulator ticks are charged. The harness converts float rewards to integer training grades and integer commands to the environment's input type. Performance uses the original unrounded return. The benchmark reward guides search, calibration and selection. No reward predictor, critic, pretrained feature extractor, test reward or state field feeds action selection. This is reward-informed training. The fixed-size latent fit, scratch arrays and retained integer models are separate from the binary release's storage budget. The reported reader bytes exclude the rest of the controller and training memory.

The original screen required at least 94% recurrence on high-service frames. For censored rows the limited-view variant narrows the service window in proportion to measured availability and estimates the two coefficients on visible support by least squares. The weighted variant scales the recurrence threshold by the square root of availability using squared integers. The RGB84 robust variant uses the limited-view reader and rejects atypical row masses outside the larger of four median absolute deviations and one eighth of the median. These are empirical reader variants. The TV test covers training and evaluation with the same interference distribution. Zero-shot invariance to unseen interference remains open.

## Reproduction

Tested locally on CPU with Python 3.10, NumPy 2.2.6, dm-control 1.0.50, MuJoCo 3.17.0 and Torch 2.4.1 for the legacy harness. Each JSON records its executed sources' hashes. The runner was extended in place to support the later profiles. Earlier hashes reflect that history. The original v5 and v6 files were left untouched. Run from the repository root with a fresh output path for training.

```sh
python -B benchmarks/v6_dmc/run.py --mode Clean --seed 0 --out scratch/clean.json
python -B benchmarks/v6_dmc/run.py --mode NoisyTV_SwitchMirror --weighted --seed 10 --out scratch/tv.json
python -B benchmarks/v6_dmc/run.py --mode RGB84 --robust --seed 110 --out scratch/large.json
python -B benchmarks/v6_dmc/run.py --replay --out benchmarks/v6_dmc/results/robust/RGB84_114.json
python -B benchmarks/v6_dmc/test_panel.py
python -X utf8 -B benchmarks/v6_dmc/summarize.py
```

Use the [ledger](RESULTS.md) seed ranges. Both original protocols omit reader flags. The limited-view TV group uses `--partial`. The two weighted groups use `--weighted`. Both robust groups use `--robust`. The paired grids can be regenerated with `cross.py --root <directory> --mode Clean --eval-seed 10000` and the corresponding TV mode for test seeds 10000–10004. It expects `<mode>_<seed>.json` and its sibling `.npz`. The JSON contains the prefix, gain, local predictor, audit decisions and individual returns. The NPZ contains only the frozen reader. Replaying clean seed 0, weighted TV seed 1 and robust RGB84 seed 114 matched the stored initial image hashes and all three sets of episode returns at absolute tolerance 1e−8 on this host.
