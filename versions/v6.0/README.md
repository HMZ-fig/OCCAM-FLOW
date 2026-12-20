# OCCAM-FLOW v6.0

**Finite integer world model · One root · Online discovery and transfer**

[Three-layer contract](../README.md) · [Language-independent algorithm](../REFERENCE_ALGORITHM.md) · [Axiom conditions](../../theory_tree/00_root_axioms/EXECUTION_REFINEMENT.md) · [Run records](results.json)

This release implements the binary, one-step specialization. A single root learns which delayed sensor lines change the outcome of its command. The observable service is transmitting a fresh bit through a designated output line. Each lane begins empty of external flows. The controller receives no score, rule, delay, cue index or shift time.

## Run

Python 3.10+ and the standard library. From the repository root run

```sh
python -B versions/v6.0/run_v60.py --scene joint --seeds 42
python -B versions/v6.0/run_v60.py --scene return --steps 3072 --seeds 42 --trace v60-trace.jsonl
python -B versions/v6.0/test_v60.py
python -I -B versions/checks/check_axioms.py
python -B versions/v6.0/evaluate.py
```

The runner emits one configuration followed by one JSON record per lane. `--trace` creates a new file and refuses to overwrite one. The evaluation script prints the complete panel. Compare parsed JSON with [results.json](results.json).

## Execution

| Layer | Implementation | Invariant |
|---|---|---|
| L1 | [Integer kernel](l1.py) · [Lane](v60.py) | One issue per reply. Reject duplicate or dirty packets. Store the raw prefix for inverse replay. |
| L2A | [Audit](l2a.py) | Score both frozen laws before learning. Separate prediction, intervention, four static rivals, tolerance and drift. |
| L2B | [Local model](l2b.py) | Only the root reads the action. Each child delivers one sensor bit after 1–3 steps. |
| L3 | [Proposals](l3.py) | Search joint contexts. One shadow. Four handoff steps. Two dormant laws with fresh revalidation. |

```text
every 128 trials
    screen a dormant law on the last block
    fit a new law on the preceding block, screen on the last
    reserve one finalist with positive savings after the edit and queue bill
next 128 trials
    use fresh replies, count omissions, retain the incumbent during audit
    require positive net ticks and all seven lower evidence crossings
next 4 trials
    select the new mapping with probabilities 1/4, 2/4, 3/4, 1
while active
    transmit via the learned inverse, monitor errors, suspend on alarm or omission
```

The planner compares the two bijections of a fair binary message to a binary command. If $Q(1\mid u=0)>Q(1\mid u=1)$, flip the message. Otherwise use identity. Both mappings induce the same uniform command law for independent fair messages. Each probe uses the identity mapping. Unbound lanes take a bounded idle block after four calibration blocks when no audit is open.

**Pricing.** Fit half-count probabilities and round onto the positive grid $1/16,\dots,15/16$. Freeze the table. Use 4,096 ticks per bit and 64 fractional wealth bits. Charge the self-delimiting edit, including the table or bank pointer, plus the new queues. Common port, input prefix and tape costs cancel on the same issued path. Report screening work separately. The 1,536-step lane reserves 321,203 logical bits, including recovery, under a 1,048,576-bit cap. [Config.layout](l1.py) gives the field budget. Python object overhead and interpreter code are outside this logical estimate.

**Risk.** In epoch $j\ge1$ each of eight tests gets $1/[128j(j+1)]$. Their total is at most $1/16$ by telescoping. The `--geometric-risk` control uses $2^{-j}/128$. At epoch 19 its threshold is $2^{26}$, above the maximum tolerance wealth $(9/8)^{128}$. This is a finite-sample obstruction even with perfect replies. Geometric spending remains available for reproduction.

## Five-seed panel

[Fixtures](run_v60.py) use a current output bit and three rotating sensor lines. The delayed world XORs the old output and action with one delayed cue. The joint world uses two. Shift reverses the mapping halfway through. Return restores it in the last third. Echo copies the action. Noise is autonomous. The same controller runs in every scene.

[Evaluation](evaluate.py) · Seeds 2100–2104 · 1,536 trials per seed, 3,072 for return · 75 trajectories · 145,920 issued trials. Development used seeds 42–46. Each cell gives the mean and population standard deviation of **all-step message matches** in percent, including calibration and idle steps. Active hits count the subset starting with a granted mapping.

| Scene | v6.0 | Root with edits disabled | Active hits / trials | Final nodes |
|---|---:|---:|---:|---:|
| Delayed | 87.50 ± 0.50 | 50.01 ± 0.73 | 5740 / 5740 | 2 |
| Joint | 87.27 ± 0.37 | 50.29 ± 0.22 | 5740 / 5740 | 3 |
| Shift | 69.99 ± 0.46 | 49.18 ± 0.74 | 3160 / 3300 | 2 |
| Return | 78.24 ± 0.38 | 49.50 ± 0.79 | 8900 / 9220 | 2 |
| Echo | 91.55 ± 0.46 | 91.55 ± 0.46 | No grant | 1 |
| Noise | 50.04 ± 0.82 | 50.04 ± 0.82 | No grant | 1 |

| Ablation | All-step matches | Observation across all five seeds |
|---|---:|---|
| Joint, `--degree 1` | 50.29 ± 0.22 | No admission |
| Return, `--no-recall` | 76.16 ± 0.44 | Final activation at 2564 vs 2436 with recall |
| Return, `--geometric-risk` | 66.97 ± 0.63 | Final revalidation failed |

**Interpretation.** In both stationary cue tasks the first grant completed at tick 388. In shift the monitor took 28 wrong actions to withdraw authority. Echo scores highly even with growth disabled because calibration sends the message directly. No echo or noise lane acquired a grant. Comparisons match input generation and trial horizons. Screening work differs across ablations.

**Scope.** This tests finite conditional prediction, lag discovery and one-step action selection. The binary service, legal actions, delays searched, calibration budget and rival set are declared. The release does not implement general multi-step probe synthesis, pixel training, or the v5.9 GPU pipeline. The seeded tapes are reproducible fixtures. Statistical guarantees require the stated conditional nulls and independent private bits in deployment. Integer decisions and inverse reconstruction are tested at the logical interface. Python provides neither physical isolation nor a reversible hardware implementation.
