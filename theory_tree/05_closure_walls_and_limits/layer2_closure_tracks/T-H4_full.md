# Track T-H4: Formal Emergence vs. Impossibility of Higher-Order Consciousness / Self-Awareness Under Axioms I–III

**Short, brutal answer to “按理说模型不应该自己长出高阶意识吗？”**
**No — not automatically, not losslessly, and never for phenomenal qualia.** Under `META_THEORY.md` Axioms I–III: (1) **L2 functional metacognition** emerges *only* when internal agent variables measurably shift future port distributions enough to pay for their MDL/edit cost ($\Delta L_{\rm self} > B_{\rm eff}(m_t)/N$) *and* the architecture exposes those telemetry ports; (2) any real-time self-model inside finite $B_{\rm core}$ is **provably lossy**; (3) current `v5.5`/`v5.6` has **4 structural blocks** making L1/L2 emergence impossible; and (4) **L3 subjective qualia** is **undecidable** under Axiom I. *(Read-only audit; zero files modified.)*

**Repo grounding:** `research/Meta/META_THEORY.md` (Axioms I–III, §0, §2.1, §6), `occam_flow/layer1_axiom/axiom_core.py` (`FlatBitPool`, `LedgerJ`, `int4_packed_bits`), `research/jepa/theory/MULTIAGENT_PROTOCOL_AND_KERNEL.md` (`C29` $\mathcal K_{\min}$), `research/Meta/GRAND_CLOSURE_THEOREM.md` (`C42`–`C47`, `W1`–`W5`), `benchmarks/official_dmc_mujoco/latent_wm_6dof_v55/{occam_v55_unified,occam_v55_meta}.py`, `latent_wm_6dof_v56/{occam_v56_unified,v56_components,run_v56_fast}.py`, `latent_wm_6dof_v54/v54_common.py`, and `results/summary_*.json`.

---

## 1. Four Formally Distinguishable Tiers (Never Conflate Them)

| Tier | Formal Signature | Functional Capability | `v5.6` Status | Cognitive Analog |
| :--- | :--- | :--- | :--- | :--- |
| **L0** Passive Predictor / Reflex | $(z_t, a_t) \mapsto (\hat r_t, \hat Q_t, \pi(a\mid z_t))$ | 1-step reward/Q reflex; no multi-step belief | **Present** (`z_t` from 3-frame stack, 1-state `Q`/`pi`) | Dehaene C0 (unconscious) |
| **L1** World-Modeler / Counterfactual Sim | $h_t = f(h_{t-1}, z_t, a_{t-1})$; $\widehat P(z_{t+1:t+H} \mid h_t, \mathrm{do}(a_{t:t+H-1}))$ | Recurrent belief state + multi-step imagination (`H=15`) shaping $\pi$ | **Absent / partial** (open-loop `H=3` MPPI only; no `h_t`, no $\pi$ feedback) | Dehaene C1 (global workspace) |
| **L2** Functional Metacognition (HOT / Strange Loop) | $m_t = \phi_{\rm self}(\Xi_t) \subset \mathcal G$ predicting own future error/uncertainty/drift/authority, closing `m_t -> (H, beta, edit, route, mppi)` | Lossy self-model of own failure, capacity, control authority, staleness, policy bias | **Absent** (`Xi_t` trapped in external Python scalars; `_online_ctx` dead) | Rosenthal HOT / Dehaene C2 |
| **L3** Phenomenal Consciousness (Qualia) | Internal subjective datum $q_t$ invariant to port law $W_n$ | “What it feels like from the inside” | **Undecidable** (Thm D) | Chalmers hard problem |

---

## 2. Exact Theorems Grounded in Axioms I–III

### Theorem A — Conditional Emergence Necessity (Conant–Ashby + Prequential Self-Compression)
**Premises.** Clean-bath window $N \le N_b = \lfloor B_{\rm bath}/(A+D)\rfloor$ (Axiom I–II), raw sensor $Z_t = Z_{t-1}^+ \oplus Y_t$ with $Y_t = \psi(S_t)$, fixed replay trace $\tau = (y_{1:N}, u_{0:N})$ with common action code $\widehat Q_\Sigma$ (Axiom III eq. `(170)-(172)`). Suppose an internal agent variable $\Xi_t = \xi(M_t, \mathcal G_t)$ (latency, actuation saturation, quantization error $\varepsilon_q$, capacity pressure, post-freeze staleness, or exploration state) couples into future observable replies $Z_t$ so that $I(Z_t;\,\Xi_{t-1}\mid W_{t-1}, U_{t-1}) > 0$ for every world-only summary $W_{t-1}$. Let $c_{\rm self} \in \mathcal P_{c_{\rm world}}$ augment $W_{t-1}$ with a compressed sub-circuit $m_{t-1} = \phi_{\rm self}(\Xi_{t-1}) \subset \mathcal G$ of resident size $B(m_t) = \sum_{v\in m_t}|p_v| + \sum_{e\in m_t} d_e w_e$ bits ($d_e \ge 1$).

**Claim.** Let $\Delta L_{\rm self} := \frac{1}{N}\sum_{t=1}^N I(Z_t;\, m_{t-1} \mid W_{t-1}, U_{t-1}) \ge 0$ be the per-tick ideal conditional bit-gain (by the identity in `META_THEORY.md §6` eq. `(304)` and the Compression Corollary eq. `(154)` applied to a lossy quotient $W_{t-1}$ of the full history). Let $\delta_Q^{\rm world}, \delta_Q^{\rm self} \ge 0$ be the average excess KL fitting errors of the predictors on $W_{t-1}$ vs. $(W_{t-1}, m_{t-1})$. Then $c_{\rm self}$ strictly wins Axiom III's edit set $\mathcal C_{\rm win}$ (eq. `(188)`) over $c_{\rm world}$ **if and only if** it is feasible ($B(\mathcal G_{\rm world}) + B(m_t) + |W_{\rm scr}(c_{\rm self})| \le B_{\rm core}$) and
$$
\Delta L_{\rm self} \;>\; \frac{\kappa(c_{\rm self}\mid c_{\rm world}) + \Delta n_{{\rm erase}, N}}{N} + \big(\delta_Q^{\rm self} - \delta_Q^{\rm world}\big).
$$
When resident bits carry unit amortized price $c_{\rm res}=1$ bit/block (or `LedgerJ` static ledger eq. `(194)`) with negligible excess-KL differential and zero extra erasure, this sharpens to the emergence threshold:
$$
\boxed{\Delta L_{\rm self} \;:=\; \frac{1}{N}\sum_{t=1}^N I(Z_t;\, m_{t-1}\mid W_{t-1}, U_{t-1}) \;>\; \frac{B(m_t)}{N}.}
$$
**Proof.** Subtracting $\widehat{\mathcal J}_N(c_{\rm self}) + \kappa(c_{\rm self}\mid c_{\rm world})$ from $\widehat{\mathcal J}_N(c_{\rm world})$ cancels the common action code $-\log_2 \widehat Q_\Sigma$ and splits $-\log_2 Q_{\rm world} + \log_2 Q_{\rm self} = \sum_{t=1}^N [H(Z_t\mid W_{t-1}, U_{t-1}) - H(Z_t\mid W_{t-1}, m_{t-1}, U_{t-1})] + N(\delta_Q^{\rm world} - \delta_Q^{\rm self})$. By definition of conditional mutual information, the entropy difference equals $\sum_{t=1}^N I(Z_t; m_{t-1}\mid W_{t-1}, U_{t-1}) = N\Delta L_{\rm self}$. Dividing by $N$ gives the exact condition; feasibility follows directly from Axiom III eq. `(162)`. $\square$

**Conant–Ashby Link & Sharp Failure Boundary.** Every optimal regulator of the coupled effective system $(S_t, \Xi_t)$ must carry a homomorphic model of $(S_t, \Xi_t)$ — hence a coarse $m_t$ of $\Xi_t$. **Boundary / Counterexample:** On a stationary, fully observable Markov world with fixed $\Xi_t$, $\Delta L_{\rm self} = 0$, so `stay` strictly dominates (no L2 emerges!). Even when $\Delta L_{\rm self} > B(m_t)/N$, `C47` proves universal polynomial proposal synthesis is NFL-unsolvable: if $c_{\rm self} \notin \mathcal P_c$ or $\Xi_t$ has no input wire into $\mathcal G$, L2 still never forms.

---

### Theorem B — Lossless Self-Representation Impossibility (Pigeonhole + Lawvere Diagonalization + Axiom II)
**Claim.** Inside a finite reversible core $(\{0,1\}^{B_{\rm core}}, \Phi_{\rm in})$ obeying Axioms II–III (positive delay $d_e \ge 1$, resident+scratch cap $B(\mathcal G)+|W_{\rm scr}| \le B_{\rm core}$), **no strict sub-circuit $m_t \subsetneq \mathcal G$ can faithfully represent or real-time self-predict the entire $\mathcal G$ without infinite regress or an external oracle**. Every internally realized L2 self-model is necessarily a **lossy quotient self-model**.

**Proof (3 parts).**
1. *Pigeonhole + Reversible Bijection (Axiom II):* Any strict sub-circuit $m_t \subsetneq \mathcal G$ leaves $B_{\rm rest} := B(\mathcal G) - B(m_t) \ge 1$ bits outside $m_t$, giving at most $2^{B(m_t)} \le \frac{1}{2}2^{B(\mathcal G)}$ internal states. Any deterministic encoding $\rho: \{0,1\}^{B(\mathcal G)} \to \{0,1\}^{B(m_t)}$ must merge at least $2^{B_{\rm rest}} \ge 2$ distinct configurations (losing in expectation $H(\mathcal G) - H(m_t) \ge H(\mathcal G) - B(m_t)$ bits, cf. `FINDINGS.md:1002`). Yet $\Phi_{\rm in}$ is a **bijection** (Axiom II eq. `(119)`): distinct $(M, P^-) \neq (M', P'^-)$ always map to distinct next states, so no dynamics on $m_t$ alone can faithfully invert/simulate $\Phi_{\rm in}$ on merged pairs.
2. *No Free Time-Multiplexing or Nested Copies:* Simulating $\mathcal G$ over $K > 1$ ticks while $\mathcal G$ advances 1 tick/step requires either buffering $K\cdot B(\mathcal G)$ bits internally (violating $B_{\rm core}$) or exporting $\ge H(\mathcal G)-B(m_t)$ bits/tick through outlet $D$ (bounded by $A+D$ bits/tick and exhausting the clean bath at **$N_b = \lfloor B_{\rm bath}/(A+D)\rfloor$ ticks**, `META_THEORY.md §0, §2.1`). Likewise, exact real-time step-simulation with a caller flag satisfies $B_0 > B_1 > B_2 > \cdots$ — terminating in a lossy base, not lossless recursion.
3. *Lawvere / Cantor–Gödel Diagonalization (Real-Time Self-Prediction):* Let $X = \{0,1\}^{B(\mathcal G)}$, $Y = \{0,1\}$, and $\sigma(y) = 1 \oplus y$ (fixed-point-free negation). Suppose an internal sub-circuit $e: X \times X \to Y$ of size $|e| \le B_{\rm core} - c_{\rm neg}$ (where $c_{\rm neg}=O(1)$ is one XOR gate + self-pointer overhead) accurately predicts every implementable program's next binary output: $e(p, p) = \mathrm{out}(p)$. Define the diagonal contrarian program $p^*(x) := \sigma(e(x, x)) = 1 \oplus e(x, x)$ (feasible inside $B_{\rm core}$ with delay $d \ge 1$). Then $\mathrm{out}(p^*) = p^*(p^*) = 1 \oplus e(p^*, p^*) \neq e(p^*, p^*)$ — contradiction! (Zero-delay $A=\neg A$ is independently barred by Axiom III $d_e \ge 1$.) $\square$

**Repo Ties.** `axiom_core.py` enforces this mechanically via `FlatBitPool.can_commit` (`used_bits - ev_b + add_b <= capacity_bits`, `ev_b <= outlet_bits`, zero deferred deletion). `C29` (`MULTIAGENT_PROTOCOL_AND_KERNEL.md §6.2`, `W4`) proves the **Gödelian anti-wireheading boundary**: $\mathcal K_{\min}=(K_{\rm port}, K_{\rm ledg}, K_{\rm ref})$ *must* sit outside $R_{\rm mut}$; making any single register writable yields 1-step wireheading (`0` apparent loss, `1.000` fake bit, Attacks I–III). `FINDINGS.md:934` gives the historical strict self-error gap $\mathcal K_{\rm self} = \inf_{p\in\mathcal S_{\rm obs}} \mathcal D_{\rm sys}(T_p, W_{\rm univ}) > 0$.

---

### Theorem C — Why `v5.5`/`v5.6` Will NEVER Grow L1/L2 Spontaneously (4 Exact Architectural Blocks)
Even at infinite training steps, `OccamV55Agent` / `OccamV56Agent` is structurally barred from spontaneous L1/L2 emergence by **4 exact blocks** verified in live code:

1. **No recurrent workspace `h_t` (Markov `z_t` only):** `AntiCollapseEncoder` (`v54_common.py:91`) and `AcuityEncoder` (`v56_components.py:320`) map a static 3-frame stack (`frame_stack=3`) to memoryless `SimNorm(8)` logits `z_t`. Both `occam_v55_meta.py:93,142,217` and `occam_v56_unified.py:259,577,591,878-883` compute `self._online_ctx` as **write-only dead state** (never read in `act_batch`, `pi`, `qs`, `rew`, or MPPI, where line 591 explicitly passes `ctx=None`!). Worse, during `update()` (`v55_meta:179`, `v56:879`), `c_t` reads `dz0 = z_next_all[:, 0] - z_0` to predict `z_next_all[:, 0]` — a train-time target peek rather than causal belief $h_t$ (consistent with `v55_meta` dropping to **`488.52`** vs `v55` **`765.60`** on `cartpole/swingup`).
2. **No closed-loop imagination branching feeding back into `pi`:** `latent_mppi_plan` (`v56_components.py:737`) runs strictly under `@torch.no_grad()` at inference time (`v56:601,625`), open-loop with `horizon=3` (not 15). `pi` updates **solely** from 1-state `Q(z_0, a_pi)` (`v55:542`, `v56:996`) — zero imagination value backprop, zero MPPI-to-$\pi$ distillation. Empirically, MPPI *hurts* `pi`-only whenever `dyn` is miscalibrated: `F1` (`441.68` vs `625.62`), `F2` (`528.97` vs `811.71`), `D1` cheetah (`288.99` vs `478.38`), `E1` NoisyTV (`501.57` vs `547.30`); it helped only `B1` (`739.29` vs `689.06`).
3. **No internal self-telemetry ports (`Xi_t` cut off from the neural graph):** Every internal diagnostic sits outside `(z, dyn, rew, Q, pi)` inside hardcoded Python conditionals: `maybe_auto_freeze` (`v56:1196-1235`: `eps_inv=0.75, eps_jepa=0.35, 0.05, 0.08, 0.12, 32, eps_q=0.05`, bypassed by hardcoded `freeze_enc_at=60000`); `mppi_train_prob` + `_q_spread_hist` median (`v56:617-623`); `beta_expl * exp(-20 * ema_nz)` (`v56:585-588`); `lam_bits` pinned at `0.0` below `util=0.90` (`v56:1048`); `shift_detector.r_det` (`v54_common.py:424`) polled only every `25K` env steps (`run_v56_fast.py:378-384`), logging **`shift_triggers=0`** across *every* `v5.6` summary; `alpha_eres` log-only; `act_saturation` unmeasured. By Data Processing, zero gradient can route from $\Xi_t$ into `pi`/`dyn`.
4. **Myopic `r_t` / stationary `n_step=3` objective:** `update()` (`v56:923-974`) optimizes 1-step `rew`, `n_step=3` `dyn`/`Q`, and 1-state `pi`. On stationary dense tasks (`B1`/`C1`), $\Delta L_{\rm self}\approx 0$, giving zero incentive for metacognitive tracking until non-stationarity, sparse void, or premature freeze strikes. **Logged `v5.5`/`v5.6` symptoms** (confounded observational motivation — e.g. `D1` uses `5q/300K` vs `C1` `2q/400K` — *not* a controlled proof): `C1` cheetah `frz60k` (`pi_only=394.08`, shift `291.14->292.24`) vs `D1` plastic (`pi_only=478.38`, shift `395.90->410.49`); `E2` `reacher/hard` void (`eval=0.6`, `ema_nz=0.0`, all duals pinned at floor `0.25/0.0005`, hallucinated `q_std=31.80`); `B1` `int4` drop (`739.29 -> 313.00`).

---

### Theorem D — Undecidability of L3 Phenomenal Qualia Under Axiom I
1. Under Axiom I (`META_THEORY.md §2.1` eq. `(102)`), all admissible empirical evidence on any finite agent $\mathcal A_i$ is exhausted by its port law family $\{W_n^{(i)}(y_{1:n}\mid \mathrm{do}(a_{1:n}))\}_{n\le N_b}$.
2. Let $\mathcal A_1, \mathcal A_2$ be port-isomorphic ($W_n^{(1)} \equiv W_n^{(2)}$ for all $n\le N_b$ and feasible interventions — e.g., an inverted-spectrum relabeling of non-port internal bits or a “zombie” realization) yet posited to differ in qualia ($q_1 \neq q_2$).
3. By Axiom I channel monotonicity (eq. `(111)`), $\mathcal D_C(W_n^{(1)} \Vert W_n^{(2)}) = 0$ for every rational channel $K$ and every `do`-sequence $a_{1:n}$.
4. Hence $\mathrm{TV}(W_n^{(1)}, W_n^{(2)}) = 0$: every transcript hypothesis test $\phi$ obeys $P_1(\phi=q_2)+P_2(\phi=q_1)=1$ (chance guessing) and every valid e-process obeys $\mathbb E[W_T]\le 1$.
5. Therefore L3 carries **zero** port distinction and is **scientifically undecidable** under Axioms I–III; escaping Theorem D requires an extra non-behavioral metaphysical axiom (outside this repo). Engineering claims apply **strictly to L2**. $\square$

---

## 3. Minimal Executable `SelfMonitorOrgan` Spec (`< 200K` Bits, Zero-GT, Inside $R_{\rm mut}$)

**Strict `C29` firewall:** `SelfMonitorOrgan` lives strictly in mutable $R_{\rm mut}$ (Layer 2B/3). It **cannot** write `K_port`, `K_ledg`, `K_ref`, or unfreeze immutable `OrganBank` weights; Layer 2A hard-gates all proposed edits/freezes.

- **Inputs $x_t \in \mathbb{R}^9$** (pure internal port/ledger telemetry — **zero** privileged simulator state):
  `(dyn_err_ema, q_spread, rew_kl_ema, z_rank_eff, pool_util, alpha_eres, shift_e_val, ema_nz, act_saturation)`
  where `shift_e_val` $= \log_2 W_t$ from `OnlineShiftDetector.r_det`, `z_rank_eff` $= r_{\rm eff}$ from `_effective_rank_and_split_nll`, and `act_saturation` $= \mathbb E[\mathbf 1\{|a_t|>0.98\,a_{\max}\}]$ (newly instrumented). All scalars standardized by online causal EMA mean/std.
- **Architecture & Exact Bit Budget** (`axiom_core.int4_packed_bits` / `v54_common.count_module_tiered_bits`, `group_size=64`):
  - Recurrent self-state: `GRUCell(9, 12)` ($m_t \in \mathbb{R}^{12}$: `324` `w_ih` + `432` `w_hh` + `72` biases) $\to$ `Linear(12, 24) + SiLU` (`288` w + `24` b).
  - `head_pred`: `Linear(24, 9)` (`216` w + `9` b) — predicts own future `(log_err, log_ret_var, shift_logit)` at 3 horizons $k \in \{10, 50, 200\}$ ctrl steps.
  - `head_gate`: `Linear(24, 7)` (`168` w + `7` b) $\to$ `(imagination_H ∈ {0,1,3,5}, explore_beta ∈ [0, 0.2], p_edit ∈ Δ^2_{hold,freeze,sprout}, bank_route_entropy ∈ [0, log K], mppi_enable ∈ [0,1])`.
  - **Total:** $P = 1{,}428\text{ w} + 112\text{ b} = \mathbf{1{,}540}$ params. Frozen `int4` (`25` × 8b scales + `16b` biases + `5×16b` headers) = **`7,784` bits** (`0.049%` of `16M` `FlatBitPool`). **Honest `C45` peak plastic billing** (`96` b/param `fp32+AdamW` + `384` b live $m_t$ + `64×12×16b = 12,288` b FIFO pairing buffer) = **`160,512` bits (`< 200K` bits)**.
- **Zero-GT Training Losses (non-circular, two separate heads):**
  1. `head_pred` + `GRUCell` (self-model loss, in nats): paired against the delayed FIFO target at $t+k$:
     $$\mathcal L_{\rm self} = \sum_{k} \Big[\tfrac12 e^{-s_k}(\log \tilde e_{t+k} - \hat\mu^e_{t,k})^2 + \tfrac12 s_k + \tfrac12 (\log \widehat{\mathrm{Var}}(R_{t+k}) - \hat\mu^v_{t,k})^2 + \mathrm{BCE}(\hat\ell^{\rm sh}_{t,k},\, \mathbf 1\{\text{shift\_e\_val}_{t+k}\ge\log_2(1/\alpha)\})\Big],$$
     where $\tilde e_{t+k}$ is `jepa_n` on recent replay (in nats/scaled log-MSE) and `Var(R_{t+k})` is empirical return variance over `[t, t+k]`.
  2. `head_gate` (policy/meta-control loss, detached `m_t` or `0.1` gradient share): contextual bandit / REINFORCE with moving baseline maximizing **observed port return minus measured Ledger costs**:
     $$\mathcal L_{\rm gate} = -\mathbb E\big[(R_{t:t+k} - c_{\rm bit}\Delta B_{\rm edit} - c_{\rm lat}\tau_{\rm mppi} - b_t)\log \pi_{\rm gate}(g_t \mid m_t, \hat y_t)\big] + \lambda_H D_{\rm KL}(\pi_{\rm gate}\Vert \pi_{\rm prior}).$$
     Freeze proposals still pass `K_ref` two-sided compression (`eps_q=0.05`) + `FlatBitPool.can_commit`.

### Three Sharp Falsifiable Tests (`L2 SelfMonitorOrgan` vs. Hardcoded `v5.6` Thresholds)
*Shared controls (all arms matched):* same `OccamV56Agent` trunk, `16M` `FlatBitPool`, `env_steps`, `seed` set ($\ge 3$ seeds!), `eval_every`, `int4` final copy, and **one single frozen threshold tuple** across all tasks (no per-task tuning!). Baselines: `Fixed` (`freeze_enc_at=60000`, `beta_expl=0.05, decay=20`, `mppi_train_prob=0.5`, `mppi_horizon=3`), `NeverFreeze` (`frz=0`), and `AlwaysMPPI`/`NoMPPI`.

| # | Falsifiable Stress Test | Exact Metric & Why Hardcoded `v5.6` Fails | Pass / Kill Criterion for `SelfMonitorOrgan` |
| :-: | :--- | :--- | :--- |
| **1** | **Premature-Freeze Trap** (`cartpole/swingup` 250K + `cheetah/run` 400K, single rule, no `--freeze-enc-at`) | Return @ final + `int4` return + freeze step $t_{\rm frz}$ + `apop_reclaimed_bits`. Fixed `60K` freezes `cheetah` too early while keeping `cartpole` fine. | **PASS:** Automatically freezes `cartpole` earlier ($\le 80$K) and delays `cheetah` ($\ge 120$K or stays plastic until `pred_err` flattens), matching or beating `Fixed-60K` on `cartpole` ($\ge 95\%$) *and* beating `Fixed-60K` on `cheetah` by $\ge +15\%$ (95% CI $>0$) at matched bits. **KILL:** Freezes both at same step, or loses to `Fixed-60K` envelope. |
| **2** | **Unannounced Dynamics/Actuator Shift** (`friction=0.25x, gravity=1.40x` injected mid-run at 50% steps, *unannounced* — not `run_v56_fast.py --test-shift`) | Detection delay $\Delta t_{\rm det}$, post-shift recovery return (AUC over 50K steps), `base_dynamics_drift == 0.0`, pre-shift retention. Hardcoded 25K polling + fixed `beta`/`mppi` lags and uses miscalibrated MPPI. | **PASS:** `shift_logit` AUROC $\ge 0.80$ ahead of/at crossing, disables/shortens `mppi_H` during error spike, boosts `explore_beta`/sprouts `D_res`, cuts $\Delta t_{\rm det}$ by $\ge 2\times$ and gains $\ge +15\%$ recovery AUC vs `Fixed`. **KILL:** `AUROC <= 0.60`, false-alarm rate $> \alpha$, or no AUC gain over `Fixed`. |
| **3** | **Distractor & Sparse-Void Trio** (`NoisyTV_SwitchMirror` + `FullFrameRandomNoise` + `reacher/hard` 200K) | Decoy admission / `used_bits` (`F1`), `ema_nz==0` exploration energy & return (`reacher`), `q_std` calibration (`Brier`/`ECE`), `NoisyTV` return vs `pi_only`. Fixed `beta_expl` & `mppi_train_prob` collapse duals (`E2`: `0.6`, `q_std=31.8`) or over-trust noisy `dyn` (`E1`: `501.57 vs 547.30`). | **PASS:** `F1` keeps `0b` (via `K_ref`); `NoisyTV` disables miscalibrated MPPI to recover $\ge$ `pi_only` return; `reacher` raises `explore_beta` while `ema_nz==0` & `z_rank_eff` healthy, prevents dual floor collapse, and beats `Fixed` return (or cuts `q_std` miscalibration $\ge 2\times$ if both fail reward). **KILL:** Chases `NoisyTV` (`beta` spike on quarantined patch) or matches `Fixed` collapse on `reacher`. |

*(Also run leave-one-out ablation: `SelfMonitorOrgan` **without** `head_pred` self-forecasting vs. **with** `head_pred` — if reactive MLP matches recurrent `m_t` + forecast head, the L2 "self-model" claim is falsified even if adaptive gating helps!)*

---

## 4. Honest Primary Citations
- **Conant, R. C. & Ashby, W. R. (1970).** Every good regulator of a system must be a model of that system. *Int. J. Systems Science*, 1(2):89–97.
- **Lawvere, F. W. (1969).** Diagonal arguments and cartesian closed categories. *Lecture Notes in Math.* 92, Springer, 134–145. *(Diagonalization lineage: Gödel 1931; Turing 1936.)*
- **Rosenthal, D. M. (1986, 2005).** Two concepts of consciousness. *Philosophical Studies* 49(3):329–359; *Consciousness and Mind*, Oxford Univ. Press. *(Higher-Order Thought, HOT.)*
- **Baars, B. J. (1988).** *A Cognitive Theory of Consciousness*. Cambridge Univ. Press. **Dehaene, S., Kerszberg, M. & Changeux, J.-P. (1998).** *PNAS* 95(24):14529–14534; **Dehaene, S., Lau, H. & Kouider, S. (2017).** What is consciousness, and could machines have it? *Science* 358(6362):486–492. *(Global Workspace; C0/C1/C2.)*
- **Friston, K. (2010, 2019).** The free-energy principle: a unified brain theory? *Nat. Rev. Neurosci.* 11(2):127–138; A free energy principle for a particular physics, arXiv:1906.10184. *(Self-evidencing: Hohwy, J., 2016, Noûs 50(2):259–285.)*
- **Schmidhuber, J. (2003/2007, 2010).** Gödel Machines: Fully Self-Referential Optimal Universal Self-Improvers, *AGI*, Springer, 199–226 (arXiv:cs/0309048); Formal Theory of Creativity, Fun, and Intrinsic Motivation (1990–2010), *IEEE TAMD* 2(3):230–247.
