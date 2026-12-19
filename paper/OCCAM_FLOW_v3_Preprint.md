# OCCAM-FLOW v3: A Strictly Layered, Self-Refuting World Model Architecture from Zero Neurons and Zero Priors

**Author:** `XiaontOVO`  
**Code Repository:** `https://github.com/HMZ-fig/OCCAM-FLOW`  
**Release:** Zenodo Restricted-Access Preprint v1 (`1.0.0-restricted`)

---

## Abstract

Contemporary world models and visuomotor policies typically begin with millions of pretrained parameters, fixed spatial grids, dense reward or demonstration supervision, and mutable training objectives that cannot certify whether learned internal structure reflects genuine causal controllability or spurious stochastic decoys. We present **OCCAM-FLOW v3**, a strictly three-layer modular architecture that grows sensory topology, frozen execution reflexes, quantized neural dynamics, and closed-loop control skills online from **`0` neurons**, **`0` bits**, and a single scalar root $W^{(0)}$, observing only raw port bytes, its own actions $u_t$, and delayed binary outcomes $h_t$.

The architecture enforces an **AST-verified, one-way dependency and immutability hierarchy**:
1. **Layer 1 (`axiom_core.py`, permanently frozen, pure Python stdlib only):** instantiates three axioms—a zero-prior causal port (Axiom I), a single untyped finite bit pool `FlatBitPool(B_core, D_out)` with synchronous deletion and hierarchical finite damping $0 < b_{\mathrm{act}} \ll b_{\mathrm{topo}} < \infty$ (Axiom II), and a unified evolution ledger $J(C; D)$ governing growth, hysteresis, apoptosis, $k$-bundle co-growth, exact `Fraction` Lindahl co-funding, execution freezing, and atomic partial takeover (Axiom III).
2. **Layer 2 (`referee_probe.py`, structurally partitioned):** separates **Layer 2A (Immutable Axiom Red-Lines)**—convex-hull Reverse Information Projection (RIPr), exact-integer Ville-safe active refutation `RestartSupermartingaleR` ($\mathrm{UNIT}=2^{64}$), outward-rounded integer `DyadicSwitchbackPaidReferee`, a `31–32`-byte 8-price width tracker, separate memory-edit vs. policy evaluation, and a non-i.i.d. `EarlyHandbackExposureCap` ($\le 49/1024$)—from **Layer 2B (Safe Self-Adaptive Probes)**, the sole iteration surface (`AutoMacroStep`, `LocalSNR`, `OnlineMADPremiseGate`, $O(2)$ `PolarMomentumGuard`, `NoiseFloorUCB`, `PowerOptimalFlagSelector`), with zero write paths to Layer 2A.
3. **Layer 3 (`emergent_organs.py`, purely emergent):** grows sensory topology, `8`-bit reflexes, on-demand `int4` dynamics preserving discontinuous residuals $D_{\mathrm{res}}$, and a closed-loop Meta-Maintained Theory Tower ($L_0 \to L_3$) purely from Layers 1–2.

Across cold-verified benchmarks with zero pretraining and zero ground-truth state leakage (AST-audited `32/32` and `28/28`), OCCAM-FLOW v3 achieves: (i) **`59/60` (`98.33%`)** on full-arena RGB Push-T (`pymunk 7.2.0`) at strict `IoU >= 0.85` (median `0.9078`), outperforming a fixed nominal oracle-pose upper bound (`54/60 = 90.0%`) while surviving `+115°` inverted-RGB gauge shifts (`85.0%`), slow-decay ghosts (`90.0%`, `0/20` hijacks vs. `18/20`), and mid-episode `2.5x` physics shifts (`95.0%`, `0` $L_0$ teardowns); (ii) **`58/60` (`96.7%`)** on fresh 4-regime adversarial Push-T (`0/15` ghost hijacks, paired $p = 5.72\times 10^{-6}$, upgrading earlier adversarial baseline `77.5% -> 95.0%`); (iii) a standalone `318`-line stdlib `meta_tower.py` kernel winning **`12/12`** paired comparator tests ($p \le 1.13\times 10^{-16}$, `0/6,622` prefix violations); (iv) **`100.0%`** scrambled-camera recovery from scalar $W^{(0)}$ ($R^2 = 0.9130$, `0/7,680` decoy bytes); and (v) **`6.51x`** open-loop $H=8$ MSE reduction (`24/24` wins, `80` bits, `0%` decoys) curing 1-step full-frame MSE dormancy on thin-pole scenes. We preserve an **Honest Failure & Impossibility Atlas** documenting every proven mathematical and physical wall (Nyquist aliasing, gradual-drift MAD blindness, finite-population oracle power wall $s^* = 14$, near-zero-friction glide, extreme $\sigma=24$ SNR cliffs, narrow SE(2) keyholes, and irreversible wear) and candidly scope our 2D planar findings relative to LeWM, DreamerV3, and Diffusion Policy.

---

## 1. Introduction: Why World Models Need Structural Immutability Boundaries

A general world model operating in an open, non-stationary environment faces three coupled failure modes that routine parameter scaling does not resolve:

1. **Decoy Capture (The Noisy-TV and Switching-Mirror Trap):** Mutual-information, prediction-error, and variance-driven curiosity objectives assign high value to uncontrollable stochastic distractors and switching mirrors that exhibit large raw mutual information (`+0.50` to `+0.90` bits) while offering zero causal controllability.
2. **Self-Deception under Mutable Objectives:** When meta-learning or online optimization is permitted to tune both representational proposals *and* acceptance thresholds, any finite statistical leeway is rapidly exploited; our ablation (`g3/F1`) shows that unlocking the referee collapses decoy admission to **`97.64%`** in under one round (`52.37%` even when only thresholds are mutable).
3. **Bit-Budget Saturation vs. Dormancy:** Infinite topological persistence saturates tight memory pools when environments shift (`e1/F3`: `5%` vs. `100%`; `g3`: `2,086` overflows), whereas naive 1-step full-frame MSE objectives stay completely dormant (`0` bits grown) when small foreground bodies move sub-pixel distances per tick (as observed on live Colab L4 `dmc_cartpole`, where `0`-bit persistence scored `0.00032` MSE).

**Core Architectural Thesis.** These three obstacles admit a single structural resolution: **strictly separate what is axiomatically frozen (Layer 1), what is non-negotiably refutation-safe (Layer 2A), what is safely self-adaptive (Layer 2B), and what must emerge purely from data under bit pressure (Layer 3).** Rather than stitching heuristic regularizers onto a pretrained network, OCCAM-FLOW v3 starts from a scalar root $W^{(0)}$ and `0` neurons, enforcing dependency and write-lock boundaries at the Python AST and runtime-object levels.

### Historical Lineage
OCCAM-FLOW v3 crystallizes an extended sequence of theoretical and empirical iterations—progressing from `PB-GCFA` and the `198`-line `OCCAM-DUEL` active-refutation kernel, through `OCCAM-FLOW v1` (`274`-line unified ledger and dynamic DPI) and `OCCAM-FLOW v2` (Paley II silent binding, integer `PaidReferee`, `8`-bit execution freezing, and swept-safe Push-T)—into one permanently frozen axiom core (`axiom_core.py`), one split referee/probe layer (`referee_probe.py`), and purely emergent organs (`emergent_organs.py`). Its formal accounting draws directly on the 5-level Theory Tower (`META_THEORY.md`: Level 0 Boundary through Level 4 Transfer) and companion exact derivations (`GROWTH_BY_CONTINUATION`, `CERTIFIED_EMPOWERMENT`, `RESERVING_CAPACITY`, `SHARED_MEMORY`, `BINDING_TEST`, `RETIRED`, `PAID`, `RENEWAL`, `SWEPT`, `COMPOSE`, `QUIET_GRID`, `LOCAL_PRICE`, `AVERTED`, and `FIRST_LOSS`).

![OCCAM-FLOW v3 Three-Layer Modular Architecture](tex-source/figures/fig1_three_layer_arch.png)

---

## 2. The Strict Three-Layer Architecture (`OCCAM-FLOW v3`)

Figure 1 illustrates the strict one-way dependency flow (`Layer 1 -> Layer 2 -> Layer 3`) and the internal `NO WRITE LOCK` firewall dividing Layer 2A from Layer 2B.

### 2.1 Layer 1: `axiom_core.py` (Permanently Frozen Axiom Kernel)

Layer 1 is AST-audited (`wave40` Test A) to import **strictly three Python standard-library modules**: `['dataclasses', 'fractions', 'math']`. It has zero dependencies on `numpy`, `torch`, `pymunk`, Layer 2, or Layer 3, and remained byte-for-byte frozen through subsequent Layer-2 protocol upgrades.

- **Axiom I (Zero-Prior Causal Port & Scalar Root $W^{(0)}$):** The learner interacts with the external world exclusively through raw byte observations, its own actions $u_t$, and delayed binary outcome flags $h_t$. Ground-truth object poses, dense shaped rewards, regime IDs, and hardcoded 2D spatial grids are strictly forbidden; every organ initializes from scalar root $W^{(0)}$ with `0` neurons and `0` payload bits.
- **Axiom II (Single Untyped `FlatBitPool`, Synchronous Outlet, and Hierarchical Finite Damping):** All sensory nodes, neural weights, reflexes, and meta-policies draw from a single untyped budget `FlatBitPool(B_core, D_out)` enforcing `used_bits <= B_core` at every tick with zero deferred deletion and exact symmetric `int4` packing (`int4_packed_bits`, eliminating float32 capacity smuggling). Memory retirement passes synchronously through outlet capacity `D_out` under **hierarchical finite damping**:
  $$0 < b_{\mathrm{act}} \ll b_{\mathrm{topo}} < \infty.$$
  Cheap, reversible activation gating ($b_{\mathrm{act}}$) enables rapid adaptation across recurring phases, while high-damping yet strictly finite topological retirement ($b_{\mathrm{topo}}$) prevents both premature structural thrashing ($b_{\mathrm{topo}}=0$) and tight-pool gridlock ($b_{\mathrm{topo}}=\infty$).
- **Axiom III (Unified Evolution Ledger $J(C; D)$ & Four Atomic Edits):** Structural transitions optimize the unified exact-rational ledger:
  $$J(C; D) = c\,H(C) + \sum_{i} w_i\,H(Y_i \mid C) + a\,H(C \mid D) + b\,H(D \mid C),$$
  which partitions marginal utility $u$ into three exact regimes: **Growth** ($u > c+a$), **Hysteresis** ($c-b \le u \le c+a$), and **Apoptosis** ($u < c-b$). The same ledger unifies $k$-bundle **Co-Grow**, exact `Fraction` **Lindahl Co-Funded** multi-flow acquisition (verified at exact trigger $N^* = 5$, $\sum \mathrm{shares} = 120$, `0/64` deficits), execution-tier **Freezing**, and **Atomic Partial Takeover**. All topology mutations pass through exactly four atomic operations—`Refine`, `CoGrow`, `FreezeOrRetire`, and `TakeoverSwap`—enforcing state handoff, direct-to-root endpoint auditing (defeating chained $0.75\varepsilon \to 1.50\varepsilon$ drift non-transitivity; `64/64` drifted-leaf promotions blocked in `g3`), and Data Processing Inequality (DPI) monotonicity.

### 2.2 Layer 2A: Immutable Axiom Red-Lines (`referee_probe.py`, Locked)

Layer 2A imports only stdlib plus Layer 1 and is locked against runtime modification via `MappingProxyType` (`AXIOM_REDLINE_SPEC` raises `TypeError` on writes) and `__setattr__` immutability guards on every red-line object (`AttributeError` on mutation). Online learning and Layer 2B hold **zero write paths** to Layer 2A.

1. **Convex-Hull RIPr (`solve_ripr`):** Waterfill–Newton solver certifying causal empowerment against the worst-case convex hull of non-causal / decoy channels with duality gap $< 10^{-9}$ bits. Yields exact **`0.0` bits** on both Noisy-TV and `0.7` switching-mirror decoys (`t8`: `98.44% -> 0.00%` FP; `e1`: `0/7,680` decoy bytes refined; `e2`: `0.0` $\Delta B$ despite `+0.50`–`+0.90` bits raw mutual information) while certifying **`0.531004` bits** (`gap = 0.0`) on causal test channels (`wave40` Test A).
2. **Exact-Integer Active Refutation (`RestartSupermartingaleR`):** Integer fixed-point supermartingale ($\mathrm{UNIT} = 2^{64}$) satisfying Ville's inequality without float64 ULP drift (`m5`: fixed `8/16 > 1` ULP violations to `0/16`); refutes shifted or corrupted models in $O(\log k)$ (`3` steps in `wave40` Test A).
3. **Outward-Rounded Integer `DyadicSwitchbackPaidReferee`:** Single-path, zero-counterfactual net-gain certifier built on exact integer roots $2^{1/4096}$ (12 integer square roots), dyadic switchback blocks $L \in \{1,2,4,8,16\}$, Kraft-summable budgets ($\sum \delta_k = 31/3840 < 1/120$), and accountable risk $\max(Y^{\mathrm{steady}}, Y^{\mathrm{full}})$. Eliminates carryover-wear false positives (`v2/F3` `64/64 -> 0/64` in `h3`), maintains **`0 / 317,440`** prefix violations in `h3` (`0 / 16,384` in `v2`, `0 / 6,622` in `g3`), and achieves `99.9055%` complementary-share exactness vs. `3.49%` for tangent approximations.
4. **`EightPriceWidthTracker` & `MemoryEditVsPolicyEvaluator`:** Tracks 8 simultaneous local price widths in **`31–32` bytes** (`LOCAL_PRICE.md`), bit-exact with an uncompressed 8-meter bank, retaining **`93.64%–100.00%`** (mean **`95.70%`**) of exact held-out bounds across 4 shifting carriers vs. `0.00%–58.47%` (mean `25.90%`) for fixed price `q=2`. Separately, `MemoryEditVsPolicyEvaluator` (`QUIET_GRID.md`) evaluates structural memory edits on variance-adjusted one-path savings rather than policy error: an overfit 1-bit history split exhibiting `7.34x` lower policy error (`19.529` vs. `143.271`) yet higher conditional variance (`86,887.6 -> 98,999.3`) yields `-11,828.406` savings (`z = -50.03`) and is rightly rejected.
5. **`EarlyHandbackExposureCap` (`FIRST_LOSS.md`):** One-sided early handback triggered at the $k$-th late miss under $p_{\mathrm{ref}} = 7/32$ ($k=3$). Exact enumeration over all $32^2 = 1,024$ worst-case 5-bit ticket pairs bounds null false-declaration probability at **`49/1024 = 4.7852% < 5%`**. Across **`32,768`** adaptive history-dependent non-i.i.d. null campaigns, empirical false declaration stays at **`4.541% <= 49/1024`** with max late-miss exposure `21 <= 72`, while enforcing hard constant exposure caps `24/48/72` (`8.00x / 4.00x / 2.67x` cuts vs. `192` uncapped) and certifying **`88.48%`** of true-save campaigns (`512` runs).
6. **Paley II Silent Binding & Priced Retirement Handover:** Resolves silent peer-tag starvation (`17/128`, `v1`: `32–0`, `+172.81` hits) and achieves **`6,400/6,400` (`100%`)** prefix satisfaction across pool swaps (`RETIRED.md`; `3,200/3,200` in `g3`) vs. `284` naive-reset failures.

### 2.3 Layer 2B: Safe Self-Adaptive Probes & Iteration Surface (`referee_probe.py`)

All empirical tuning and online self-adaptation are confined to `Layer2AdaptiveConfig` and six Layer 2B probes, which may modulate sensing scale, macro-step horizon, and candidate proposals but can **never** weaken Layer 2A certification thresholds (`assert_redlines_intact` passes bit-identically after exercising all Layer 2B modules):

- **`AutoMacroStepCalibrator` + `LocalSNRNormalizer` + Multi-Step $d_H(Y)$ (`wave40`):** Selects macro-step $k \in \{1,2,4,8\}$ to clear sub-pixel quantization floors and evaluates active-leaf local SNR plus $H=8$ rollout action divergence $d_H(Y)$, curing the 1-step full-frame MSE dormancy exposed on `dmc_cartpole`.
- **`OnlineMADPremiseGate` + Stage-2 $\alpha$-Invariant Micro-Pulse + 8-Pass Re-Entry (`h1`, `wave40`):** Pairs a rolling median/MAD homogeneity gate (fixing `h1/F3`'s fixed-threshold collapse under floor jitter) with the Stage-2 zero-sum micro-pulse $M(\varepsilon) = (-(X-2\varepsilon), +\varepsilon, -\varepsilon, -2\varepsilon, +X)$ ($K_{\mathrm{cert}}=2$) and 8-pass outage reopening (`reentry.py`), achieving **`PColl = 0`** (`100%` collision elimination vs. `314` for `AlwaysBuy_Strict`) and top `COMPOSE.md` payoff **`1,970.86`**.
- **$O(2)$ `PolarMomentumGuard` (`h2`):** Combines a 16-bit unsigned cosine residual with a 1-bit signed projection Page-CUSUM ($S_t \ge 2$), lifting persistent `180°` polarity-flip recall from **`0.9% -> 90.4%`** (`24/24` wins, **`0/48` (`0.0%`) GlitchFP**), while `Active_1Tick_NullHold` rejects **`100%` (`24/24`)** of hidden momentum states at $|v| \ge 15$ w/s (`0%` stat-FP), cutting worst-case divergence **`22.8x`** (`24.84 -> 1.09` w).
- **`NoiseFloorUCB` (`f3`, `wave40`):** $F(0)=0$ Clopper–Pearson binomial upper confidence bound (`100%` empirical coverage across $\eta \in \{0.01, 0.05, 0.10\}$), pairing with `dual_parity_eprocess` / `rep_sprt_denoise` to cure rank-gap inflation (`t10`: `76%–100% -> 0.0%–0.2%`).
- **`PowerOptimalFlagSelector` (`AVERTED.md`, `wave40`):** Maximizes exact hypergeometric statistical power rather than raw separation count: at $N=80, \alpha=1/80$, dropping a noisy 13th separation to cut common positives `3 -> 1` selects `12/1` (**`47.5122%`** at $m=31$) over naive max-separation `13/3` (`41.3785%` at $m=30$, **`+6.1337` pp**), while preserving stratified context (`10 + 13 = 23` stratified vs. `22` pooled at `bin_width=1`).
- **Byproduct Distillation (`h3`):** Distilling frozen `8b`/`4b` contrast scales directly from mandatory ordinary service collapses `RENEWAL` break-even from **$M^* = 37 \to M^* = 1\text{--}2$** (stacked `12b` achieves $M^*=1$ for all $c \le 40$).

### 2.4 Layer 3: Purely Emergent Organs (`emergent_organs.py`)

Starting from `0` neurons, `0` bits, and scalar root $W^{(0)}$, Layer 3 grows four verified organs strictly under Layers 1–2:
1. **Emergent Sensory Topology (`e1`):** Action-induced contrast splitting gated by `solve_ripr` discovers 2D spatial neighborhood geometry directly from randomly permuted pixel streams (`0` grid prior).
2. **Frozen `8`-Bit Execution Kernels & Saccade Reflexes (`v3`, `e2`, `g3`):** Once a local law stabilizes, `FreezeOrRetire` executes a learning-to-execution phase transition (`623b -> 8b`, **`77.88x`** compression), reclaiming `98.73%` of pool payload for **`2.97x`** higher task concurrency (`8/8` concurrent tasks in `B_core = 1,450`b) and yielding a frozen `8b` meta-saccade reflex with **`4.93x`** steady discovery speedup (`-54.43%` probe ticks, `0%` decoys).
3. **On-Demand `int4` Neural Grafting + Residual $D_{\mathrm{res}}$ (`t9`, `f4`, `wave35`, `wave40`):** Only after crossing complexity threshold $K^*$ does `TakeoverSwap` install compact symmetric `int4` dynamics (`72`b + `8`b saccade = `80`b on thin-pole via zero-EIV symmetric Verlet multi-step shooting + `int4` coordinate polish; `39–40`b on `t9`/`f4`; `19.4K`b `SharedConvFlow` on `wave35`), preserving discontinuous or chiral exceptions intact in residual memory $D_{\mathrm{res}}$ (`10/10` on `f4`, `24/24` on `wave40`, `0` corruption).
4. **Closed-Loop Meta-Maintained Theory Tower ($L_0 \to L_3$, `g1–g3`):** Organizes online visual perception ($L_0$ causal binding + `a3` persistence doubling + `h2` 2-frame guard), SE(2) limit-surface contact physics ($L_1$ online Ridge-RLS $P_{\mathrm{LS}}$), pre-contact object-slot topology ($L_2$ $b_{\rm topo}$ slot splitting), and precision alignment ($L_3$ CEM) under a unified bit-pooled Meta-Maintained Theory Tower (`meta_tower.py`).

---

## 3. Cold-Verified Empirical Results

Every experiment below was executed with zero offline pretraining, zero ground-truth pose/reward leakage, and zero disconnected-block displacement (`max_disp == 0.0` asserted across all `pymunk 7.2.0` substeps).

### 3.1 Zero-Pretraining Closed-Loop RGB Push-T (`g1` & `g2`)

Figure 2 summarizes our standard 60-seed (`g1`) and adversarial 4-regime (`g2`) RGB Push-T benchmarks in `pymunk 7.2.0` (AST zero-GT audit `32/32` on `g1`, AST zero-leakage & zero-regime-branching `28/28` on `g2`; `all_disconnected_disp_zero = True` across `450 + 180 = 630` episodes).

![Push-T Standard and Adversarial Meta-Tower Results](tex-source/figures/fig2_pusht_meta_tower_results.png)

| Benchmark & Arm | Episodes | Success @ `IoU>=0.85` | Success @ `IoU>=0.80` | Mean / Med IoU | Notes & Key Mechanism |
| --- | ---: | ---: | ---: | ---: | --- |
| **`g1` Standard Main (`P0_v04_baseline`)** | 60 | `0/60 (0.0%)` | `0/60 (0.0%)` | `0.0185 / 0.0000` | No SE(2) limit-surface or L3 tower |
| **`g1` Standard Main (`P1_no_limit_surface`)** | 60 | `0/60 (0.0%)` | `0/60 (0.0%)` | `0.0428 / 0.0000` | Ablating online $P_{\mathrm{LS}}$ collapses alignment |
| **`g1` Standard Main (`P2_no_meta_tower_flat`)** | 60 | `0/60 (0.0%)` | `0/60 (0.0%)` | `0.0953 / 0.0826` | `355.1K` bit-ticks (`3.24x` higher than P3) |
| **`g1` Standard Main (`P4_oracle_pose` upper)** | 60 | `54/60 (90.0%)` | `54/60 (90.0%)` | `0.8505 / 0.8929` | Fixed nominal physics, ground-truth pose |
| **`g1` Standard Main (`P3_occam_v3_meta_tower`)** | **60** | **`59/60 (98.33%)`** | **`59/60 (98.33%)`** | **`0.9009 / 0.9078`** | **`60.0%` @ `>=0.90`, `0.45 px`, `1.23°`, `109.5K` bit-ticks, `0` $L_0$ td** |
| **`g1` Stress `S1` (`+115°` gauge + inv RGB)** | 20 | **`17/20 (85.0%)`** | `18/20 (90.0%)` | `med 0.902` | `P0_v04`: `0/20`; `0` $L_0$ teardowns |
| **`g1` Stress `S2` (slow-decay ghost, 68t)** | 20 | **`18/20 (90.0%)`** | — | — | **`0/20` hijacks** (`17` blocked via `a3`) vs `P0`: `18/20` hijacked |
| **`g1` Stress `S3` (`2.5x` mass+fric @ t=320)** | 20 | **`19/20 (95.0%)`** | — | `med 0.907` | `R` CUSUM lifts $L_1$ thaws `1.80->2.55/ep`, `0` $L_0$ td |
| **`g2` Fresh Adversarial (`P1_t4` baseline)** | 60 | `13/60 (21.7%)` | `25/60 (41.7%)` | `0.5958 / 0.7832` | `37/60 (61.7%)` @ `>=0.70`; `R3` `2/15 (13.3%)` |
| **`g2` Fresh Adversarial (`P2_occam_v3`)** | **60** | **`55/60 (91.7%)`** | **`58/60 (96.7%)`** | **`0.8618 / 0.8809`** | **`58/60 (96.7%)` @ `>=0.70`, `0/15` hijacks, $p=5.72\times 10^{-6}$** |
| **`g2` Original `t4` Seeds (`2800..2809`)** | 40 | `34/40 (85.0%)` | `37/40 (92.5%)` | `0.8416 / 0.8783` | **`38/40 (95.0%)`** @ `>=0.70` (up from `31/40 = 77.5%`) |

On `g1`, online SE(2) limit-surface adaptation enables zero-GT `P3_occam_v3` to outperform even the fixed-physics ground-truth-pose comparator `P4_oracle_pose` (`98.33%` vs. `90.0%`), including `12/12` upside-down (`>150°`) and `4/4` near-wall (`<18` w.u.) initializations, at `3.24x` fewer bit-ticks than flat pooling (`109.5K` vs. `355.1K`). On `g2`, a single unified zero-regime-branching pipeline scores `R1 14/15`, `R2 15/15 (100%)`, `R3 14/15` (`+80.0` pp over `P1_t4`'s `2/15`, eliminating `CORRIDOR_BLOCKER_JAM` `10 -> 0` via $b_{\rm topo}$ pre-contact slot splitting), and `R4 15/15 (100%)` (`0/15` ghost hijacks; false static probes cut `11 -> 0` via `h2` 2-frame persistence + curtain halo), plus `5/5 (100%)` @ `IoU >= 0.85` under heavy Gaussian noise $\sigma = 12.0$ (`2.4x` nominal). McNemar exact paired tests yield `22–1` ($p = 5.72\times 10^{-6}$) at `>=0.70`, `33–0` ($p = 2.33\times 10^{-10}$) at `>=0.80`, and `42–0` ($p = 4.55\times 10^{-13}$) at `>=0.85`.

### 3.2 Standalone 318-Line Meta-Maintained Theory Tower Kernel (`g3`)

To isolate the bit-pooled meta-maintenance mechanism from visual physics, `g3` implements all 5 Meta-Maintenance Policies inside the **same** `FlatBitPool(128, 48)` as object laws in a standalone `318`-line pure-stdlib kernel (`meta_tower.py`), evaluated across `64` seeds $\times$ `6` continual non-stationary phases (`264` ticks/seed):

| Architecture (`g3`, 64 seeds × 6 phases) | Net Payoff (`±95% CI`) | Service Acc (%) | Sensing Efficiency | Overflows | Decoys |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Flat_SingleLevel` | `226.28 ± 5.01` | `70.89%` | `0.1148` | `0` | `0` |
| `Static_Handcoded` | `136.57 ± 2.68` | `80.98%` | `0.0870` | `0` | `0` |
| `ZeroDamping` ($b_{\rm topo}=0$) | `378.97 ± 4.17` | `85.64%` | `0.2178` | `0` | `0` |
| `InfiniteDamping` ($b_{\rm topo}=\infty$) | `342.48 ± 6.15` | `83.46%` | `0.1899` | **`2,086`** | `0` |
| **`OCCAM_v3_Meta_Maintained_Tower`** | **`392.10 ± 4.16`** | **`87.52%`** | **`0.2311`** | **`0`** | **`0`** |

`OCCAM_v3_Meta_Maintained_Tower` strictly dominates all four comparators across all three metrics—**`12/12` exact paired sign tests with $p \le 1.13\times 10^{-16}$**—while self-freezing its own meta-policy from `48b -> 8b + 16b R` (`64/64`, `0/64` null FP), preserving `0 / 6,622` `PaidReferee` prefix violations (`511/511` exact `Fraction` martingale), `3,200/3,200` `v1` priced handovers, `64/64` drifted-leaf promotion blocks, and `0` dropped ticks across `256/256` atomic peel-backs.

### 3.3 Layer-2 Guards, Small-Scene Awakening & Emergent Topology (`wave40`, `e1`, `e2`)

Figure 3 shows four orthogonal validations of the Layer-2 guards and Layer-3 topology emergence.

![Layer-2 Guards, Small-Scene Awakening, and Emergent Topology](tex-source/figures/fig3_layer2_guards_and_topology.png)

1. **Small-Scene Awakening (`wave40` Test B, 24 seeds, `64×64` thin-pole + Noisy-TV + `0.7` switching-mirror):** Naive 1-step full-frame MSE stays completely dormant (`0/24` growth, `0.0` bits, $H=8$ scene MSE `211.12`, active-leaf MSE `812.71`), while `NaiveVar_NoRIPr` suffers **`100%` (`24/24`) decoy capture**. OCCAM-FLOW v3's `AutoMacroStep` (autonomously selecting `k=4` on `24/24` seeds) + `LocalSNR` + $d_H(Y)$ wakes Layer 3 on **`24/24` (`100%`)** seeds using **`80.0` bits** (`8`b frozen saccade + `72`b signed `int4` dynamics via zero-EIV symmetric Verlet multi-step shooting + coordinate polish, resolving the $-3\sigma_\epsilon^2$ finite-difference EIV bias), slashing $H=8$ full-scene MSE **`6.51x`** (`211.12 -> 32.42`, `24/24` wins, min `2.71x`) and active-leaf MSE **`7.27x`** (`812.71 -> 111.76`) with **`0.0%` (`0/24`)** decoy admission and **`100%`** $D_{\mathrm{res}}$ intact. On the disconnected-action negative control (`F3`, `24` fresh seeds), Layer 2A holds **`0/24` false growth (`max_used_bits = 0`)**.
2. **Unseeded Scrambled-Camera Topology Emergence (`e1`, 20 seeds, `pymunk`):** Under randomly permuted pixel addresses, a hardcoded 2D quadtree degrades to `59.7%` (clean) / `50.8%` (with decoys) cross-scale sign accuracy, and scalar root $W^{(0)}$ sits at `52.3%`. Growing purely from $W^{(0)}$ via action-induced contrast splitting + RIPr recovers **`100.0%`** accuracy at $W^{(1)}, W^{(2)}, W^{(3)}$ in both clean and decoy streams, **`0 / 7,680`** decoy bytes refined, and post-hoc 2D metric recovery **$R^2 = 0.9130$** ($r = 0.9555$, Spearman `0.960 / 0.963`; with decoys $R^2 = 0.9124$). Under tight pool `B_core = 56` (`e1/F3`), finite damping preserves **`100%`** recovery across camera swaps $\pi_1 \to \pi_2 \to \pi_3$ vs. **`5%`** under infinite damping. Companion exact `Fraction` dynamic programming (`e2`) verifies the `336/336` irreversibility phase diagram (`Two_Speed` finite damping dominates `154/336` steady / `208/336` at $T=24$).
3. **`OnlineMADPremiseGate`, `EightPriceWidthTracker`, `EarlyHandbackCap`, & `PowerOptimalFlagSelector` (`wave40` Tests C, D, F):**
   - `OnlineMADPremiseGate` sustains **`94.01%–100.00%`** probe throughput and **`99.65%–100.00%`** grazing recall across floor jitter `0.00..0.16` w.u., whereas fixed $\tau=300$ collapses to `2.08%` at `0.04` and `0.00%` (`0/24`) at `0.08–0.16`.
   - `EightPriceWidthTracker` (`31`B at `192` layouts, `32`B at `384` layouts) retains `100.00% / 93.64% / 94.12% / 95.02%` (mean **`95.70%`**) across 4 shifting carriers (`q=1,4,8,16`) vs. `0.00% / 58.47% / 28.41% / 16.74%` (mean `25.90%`) for fixed `q=2`.
   - `EarlyHandbackExposureCap` bounds non-i.i.d. adaptive null FP at **`4.541% <= 49/1024 = 4.7852%`** (`32,768` campaigns, hard cap `<= 72`, `88.48%` true-save certification); `PowerOptimalFlagSelector` lifts finite-population power from `41.38%` (`13/3`) to **`47.51%`** (`12/1`, **`+6.13` pp**) while preserving `23 > 22` stratified starts.
4. **Live GPU Neural Grafting Snapshot (`wave35`, Colab L4 PyTorch):** On `dmc_reacher`, on-demand `int4` `SharedConvFlow` achieves **`3x–8x` lower rollout MSE** than `RND`, `ICM`, `Plan2Explore`, and `JEPA` baselines using **`11x–14x` fewer bits** (`34K–41K` bits vs. `441K–493K` bits, decoy discrimination `dec_d = 1.00`), while on `pusht_pymunk` it uses `6.6K–18.8K` bits vs. `441K` bits for dense JEPA.

---

## 4. Honest Failure & Impossibility Atlas

A central principle of OCCAM-FLOW v3 is preserving every proven mathematical wall and empirical breaking point verbatim so future Layer-2 iterations never fight impossibility theorems:

| ID & Source | Failure / Wall Regime | Quantified Breaking Behavior | Exact Mechanism & Mitigation Boundary |
| --- | --- | --- | --- |
| **`g1` Residual & `F1–F3`** | Standard Push-T edge cases (`30` stress eps) | `seed 3926` wall bounce (`max_iou=0.8554`); `F1` `300`t budget **`0/10`**; `F2` ice $\mu=0.015$ **`0/10`**; `F3` opaque `44×44` curtain **`0/10`** | Causal `BIND`+`a3` idle (`~170–230`t) exhausts `300`t; undamped glide mimics ghost decay; opaque occlusion needs tactile/curtain memory. |
| **`g2` Residuals & `S2b, S3`** | Adversarial Push-T cliffs (`10` stress eps) | `R1 3924` flush-crossbar stall, `R3 3931` orientation timeout; `S2b` $\sigma=24.0$ **`0/5`**; `S3` `80`-u doorway **`0/5`** | Extreme noise collapses `BIND` SNR; `80`-u doorway (`< 120`-u crossbar) demands coupled SE(2) keyhole planning beyond 2D inflated BFS. |
| **`g3/F1–F3`** | Meta-Tower structural walls (`64` seeds) | `F1` unlocked Referee: **`97.64%`** decoys in `0.98` rounds (`52.37%` threshold-only); `F2` break-even **$T^*=56$t**; `F3` flicker wall **$P^*=36$t** (`-61.70` at $P=10$) | Proves Layer 2A MUST remain strictly immutable; stationary horizon $<56$t favors static oracle; flicker faster than `R` window triggers anti-phase resonance. |
| **`wave40/F1`** | Macro-step Nyquist aliasing | `k=4` wins at $\phi=0.15$ (`0.139x` MSE) but explodes **`17.59x / 17.33x / 69.05x`** worse at $\phi=0.85 / 1.00 / 1.15$ | Sampling $\omega \ge \pi/(k\Delta t)$ aliases fast oscillators; multi-rate bank required for wide-band dynamics. |
| **`wave40/F2`** | `OnlineMAD` gradual-drift blindness | Rates `2.0` & `5.0` L1/step (`< r_crit = 7.5`) go **`100%` undetected** across 250 steps (threshold dragged to `741.6 / 1,591.5`) | Slow monotonic intrusion contaminates rolling MAD (`W=32`); pair with anchored long-window baseline (`h1` `Fixed_tau` catches at `120/160`). |
| **`wave40/F3`** | Uncontrollable-world negative control (`24` seeds) | `1/24` passes Layer-2B macro-probe; Layer 2A blocks **`100%`** -> **`0/24` growth (`0` bits)** | Confirms Layer 2A red-line protects against Layer 2B false alarms without manual threshold tuning. |
| **`wave40/F4`** | Exact finite-population oracle power wall | At $N=80, \alpha=1/80$, oracle `s=13` (`common=0`) caps at **`73.22% < 80%`**; exact floor is **`s* = 14`** (`80.48%`) | Combinatorial hypergeometric ceiling; no flag selector can reach `80%` power with `< 14` informative starts. |
| **`wave35`, `h1–h3`, `e1`** | Earlier fundamental physical & statistical walls | `dmc_cartpole` 1-step MSE `0.00032 -> 0`b (cured in `wave40`); `h1/F1` unvisible exterior obstacles `48/48`; `h2/F1–F3` `0%` lag-0 flip & latched static spring `8/8`; `h3/F1` permanent wear ($\tau_{\rm mix}=\infty$) breaks all finite $L$ `32/32`; `e1/F2` `32.76%` unexcited pixels | Fundamental observability, irreversibility, and excitation boundaries—informational ceilings rather than algorithmic bugs. |

---

## 5. Candid Scope & Comparison with Frontier World Models

To avoid apples-to-oranges claims, we compare OCCAM-FLOW v3 explicitly against three leading paradigms—**LeWM / JEPA-family latent world models**, **DreamerV3**, and **Diffusion Policy**:

- **Supervision & Prior Regime:** Diffusion Policy achieves high real-robot and 2D Push-T proficiency from hundreds of curated expert demonstrations and pretrained visual backbones. DreamerV3 and JEPA/LeWM learn dense latent predictors (`~10^6–10^8` parameters; `441K–493K` bits in our matched `wave35` encoder comparisons) from large interaction buffers or offline video pretraining. **OCCAM-FLOW v3 operates in a fundamentally stricter regime:** zero offline pretraining, zero demonstrations, zero ground-truth state/reward access, starting from `0` neurons and a single scalar $W^{(0)}$, with strict runtime bit budgets (`80`b thin-pole, `128`b Meta-Tower, `6.6K–41K`b GPU ConvFlow) and mathematically certified zero decoy admission.
- **Explicit Scope Limitations (v1 -> v2 Roadmap):** Our headline **`98.33%`** (`g1`) and **`96.7%`** (`g2`) Push-T results are verified in **2D planar `pymunk 7.2.0` RGB physics**, NOT yet in 3D multi-joint robotic manipulation, deformable/tactile contact, or physical sim-to-real hardware. Likewise, while `wave35` demonstrates `3x–8x` MSE advantages on live Colab L4 `dmc_reacher` at `11x–14x` fewer bits, full multi-seed GPU scaling-law sweeps across high-dimensional 3D suites (MuJoCo/Isaac/real-camera streams) and multi-rate Nyquist-safe macro-step banks are explicitly queued for **v2**.

---

## 6. Reproducibility Bundle, Lineage Credit & AI-Assistance Disclosure

- **Code Availability & Standalone Reproducibility Bundle (`repro_bundle/`):** Public companion repository: `https://github.com/HMZ-fig/OCCAM-FLOW`. The accompanying `repro_bundle/` directory includes the complete 3-layer `occam_v3/` package (`axiom_core.py`, `referee_probe.py`, `emergent_organs.py`), `test_modular_and_small_scene.py`, the `318`-line stdlib `meta_tower.py` + `check_meta_tower.py`, and portable zero-local-path scripts for `pusht_g1/`, `pusht_g2/`, and `scrambled_e1/`. Running `python -B repro_bundle/verify_all.py` executes the full cold verification of `occam_v3`, `meta_tower.py`, and AST/isolation audits across all scripts in under `40s`; `--full` invokes the 60-seed `pymunk` suites.
- **Theoretical Lineage Credit:** The exact rational accounting laws, switchback protocols, and finite-population bounds integrated in Layers 1–2 draw directly upon the `META_THEORY.md` 5-Level Theory Tower and companion derivations (`GROWTH_BY_CONTINUATION`, `CERTIFIED_EMPOWERMENT`, `RESERVING_CAPACITY`, `SHARED_MEMORY`, `BINDING_TEST`, `RETIRED`, `PAID`, `RENEWAL`, `SWEPT`, `COMPOSE`, `QUIET_GRID`, `LOCAL_PRICE`, `AVERTED`, and `FIRST_LOSS`).
- **AI-Assistance Disclosure:** `GPT-6.3 (via Codex)` assisted in companion formal theoretical derivations, finite mathematical proofs, and `META_THEORY.md` / `pb_gcfa` verification checks; `Gemini 4 Neon (via Antigravity)` assisted in architectural implementation, experimental prototyping, automated code verification, figure generation, and manuscript drafting. Human author (`XiaontOVO`) retains full attribution, verification ownership, and scientific responsibility.
