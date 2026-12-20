# Published JEPA Frontier Literature Analyzed as a Causal Flow (`W_lit`)

> **Ontological Alignment (`META_THEORY.md` §1–§4):** A Joint-Embedding Predictive Architecture (JEPA) is literally a single cross-tier approximate simulation morphism $\phi = (\alpha, \beta): W_{\mathrm{raw}} \rightsquigarrow_{\delta_{\mathrm{step}}} W_{\mathrm{latent}}$: the encoder $\mathrm{Enc}$ is the state compiler $\alpha$, the latent predictor $P_\phi$ is the coarse generator $G_{\mathrm{coarse}}$ with $T$-step error bound $\delta_{\mathrm{step}}\Phi_\gamma(T)$, and hierarchical `H-JEPA` is a multi-timescale proxy tower.
> **Citation Discipline:** Every arXiv ID and quantitative figure below comes strictly from verified primary literature retrieved during this study; unretrieved breakdowns are marked qualitative rather than extrapolated.

---

## 1. Three Historical JEPA Schools (2021–2026) as Degenerate Slices of Axioms 1–3

All major JEPA lines collapse under a single **Master 3-Axiom JEPA Variational Equation** (`META_THEORY.md` §2.1, §3.2, §4.6):
$$\min_{\alpha_\theta,\, G_\phi,\, z}\;\Big[\lvert p_\theta\rvert + \lvert p_\phi\rvert + C(z) + w\log_2\!\big(c_{\mathrm{plan}}/\epsilon_{\mathrm{step}}\big)\Big] \quad\text{s.t.}\quad \mathcal{E}_T(\alpha_\# W_0 \Vert G_\phi^{(T)}) \le \delta_{\mathrm{step}}\Phi_\gamma(T) \le \varepsilon \;\land\; q_{\mathrm{safe}}(\hat{p}_{\mathrm{inv}}) < 1 - \frac{1}{\rho}.$$

| Historical School & Representative Models | Core Mathematical Mechanism & Strongest Proven Guarantee | Verified Empirical Ledger | Hidden Assumption & Collapse Barrier |
| :--- | :--- | :--- | :--- |
| **School 1: Implicit Anti-Collapse Dynamics**<br>`I-JEPA`, `V-JEPA 1/2/2.1`, *Drive vs. Decay* (De Melo Costa et al., NeurIPS) | Dual-timescale non-equilibrium gradient flow (`stop-grad` + EMA + narrow predictor); *Drive vs. Decay* proves collapse vs. emergence phase ratio $\mu_i = \gamma_i / \sigma_i$ and introduces `ResidualPred`. | Fast training without pixel decoding; `V-JEPA 2 / 2.1` scales spatiotemporal video representations for manipulation and dense vision. | **No explicit capacity floor + slow-background bias:** Fragile hyperparameter transient; prioritizes high-autocorrelation background patches, lagging static spatial `DINOv2` features on geometric navigation (*PointMaze*, *Two-Room*; Terver et al., `arXiv:2512.24497`). |
| **School 2: Explicit Gaussian / Covariance Information**<br>`VICReg`, `C-JEPA`, `LeJEPA/SIGReg`, `Klindt et al.` (`arXiv:2605.26379`), `LeWM` (`arXiv:2603.19312`), `λ-JEPA` | `C-JEPA` adds VICReg covariance to I-JEPA; `LeJEPA` enforces isotropic $\mathcal{N}(0, I_d)$ via linear-time Epps-Pulley `SIGReg`; Klindt–LeCun–Balestriero (NeurIPS 2026, Lean 4) prove $\mathcal{L}(h)\ge 2(1-\rho)n$ with linear identifiability **iff** true latents are Gaussian under stationary additive-noise transitions. | `LeJEPA` eliminates EMA/`stop-grad` (~79% ImageNet-1k ViT-H/14 probe); `LeWM` (~15M params) trains end-to-end from raw pixels, hitting **~87%–96%** on *PushT* at up to **48x faster** planning than foundation WMs. | **Passive Gaussian assumption & "Artifact Sphere-Filling":** (i) Zero `do(a)` action grounding; (ii) `LeWM` underperforms on simpler 2D *Two-Room* ($d_s=2 \ll d$); (iii) `λ-JEPA` exposes backbone rank collapse beneath healthy heads; (iv) easy slow background/static artifacts fill the Gaussian sphere even as training loss & `SIGReg`/`RankMe` look healthy. |
| **School 3: Multi-Step Rollout & Hierarchical Planning**<br>`DINO-WM`, `V-JEPA 2-AC`, `H-JEPA` (Zhang et al., `arXiv:2610.06805`), `Alrasheed et al.` (`arXiv:2609.39235`), `CALI` (Dec 2026), `CF-JEPA` (`2610.00727`), `AVL-JEPA` (`2610.03587`), `JEPA-Bisim` (`2602.18639`), `HPI-JEPA` (`2609.33497`), `SCALE` (`2608.16287`), `LEAP` (`2609.03294`), `Fast-LeWM` (`2606.26217`), `MoP-JEPA` (2026) | Latent $K$-step imagination + CEM/gradient MPC; `H-JEPA` stacks multi-timescale subgoal tiers; `CALI`/`CF-JEPA`/`JEPA-Bisim` fight distractors; `SCALE` calibrates pairwise distances; `LEAP` adds terminal state energy; `MoP-JEPA` uses $K$ hard-assigned heads. | `H-JEPA` lifts Visual *AntMaze* from **18% (flat) to 73%**; Alrasheed et al. (`2609.39235`) scale predictors **81x (`3.75M -> 305.5M`)** without breaking short planning horizons yet lift VLA action selection from **65% to 77%**; `CALI` lifts distractor-shifted *PushT* from **16.9% back to >90%** (clean **92.0%**); `LEAP` lifts frozen `LeWM` from **77.5% to 94.8%**; `HPI-JEPA` hits **91.9%** on *OGB-Cube*; `MoP-JEPA` lifts stochastic *OGBench* from **2%–9% to 85%**. | **Open-loop horizon wall + unclosed joint seam:** Autoregressive rollout drift & contact symmetry-breaking cap horizon regardless of predictor scale; no single method jointly closes distractors, non-Gaussian joint limits, contact jumps, off-manifold $\gamma_\perp > 1$ drift, and stochastic collapse-vs-leakage. |

---

## 2. Six Quantitative Published Anomalies Explained by Axioms 1–3

```
                       [Master 3-Axiom JEPA Core: W_act (x) W_inv]
              /                  |                     |                   \
   Surgery 1: do-Hankel   Surgery 2: Ortho-Bit   Surgery 3: Pullback    Surgery 4: Anchor
   Controllable Quotient   Innovation Latent z   + Quasimetric + q_safe  p_inv Early-Stop
   (CQ-JEPA, G_H^do)       (OrthoBit-CQ-JEPA)    Adaptive W2 Retention   & CausStdLib Tower
```

1. **Anomaly 1 — The `LeWM` Low-Dimensional *Two-Room* Paradox (`arXiv:2603.19312`):**
   - *Published fact:* `LeWM` hits ~87%–96% on *PushT* yet underperforms on simpler 2D *Two-Room* ($d_s = 2$).
   - *3-Axiom cause (Theorem J1a):* Isotropic `SIGReg` ($\mathrm{Cov}(z)=I_d$) on a bounded 2D room ($d \gg d_s=2$) forces $(d - 2)$ excess dimensions to absorb nonlinear wall/Hermite artifacts, crushing Euclidean SNR to $O(d_s/d)$.
2. **Anomaly 2 — The `92.0% -> 16.9%` Distractor Cliff (`CALI`, Dec 2026) & `IDM1` Blindness:**
   - *Published fact:* Unseen background sprites drop `LeWM` *PushT* by `-75.1 pp`; `CALI` recovers `>90%` via paired cross-view augmentations + 1-step IDM.
   - *3-Axiom cause (Theorem J1a/b):* Smooth sprites have lower 1-step error than controlled dynamics and fill $(d - d_s)$ isotropic axes. Without paired views, 1-step IDM cannot purge nuisance axes from Euclidean planning and misses $k\ge 2$ indirectly actuated variables ($a\to v\to q$ or contact-pushed objects).
3. **Anomaly 3 — `SCALE`'s Privileged-State Geometry Gap (`arXiv:2608.16287`):**
   - *Published fact:* Calibrating pairwise distances on frozen `LeWM` lifts planning without changing the encoder, but requires ground-truth state distances.
   - *3-Axiom resolution (Theorem J2 Corollary):* Self-supervised $\mathbf{G}_H^{\mathrm{do}}$ recovers the controllable quotient metric purely from counterfactual rollouts in frozen $P_\psi$ — zero privileged state labels, zero rewards, zero retraining.
4. **Anomaly 4 — The Logarithmic Open-Loop Horizon Wall & `LEAP`'s `77.5% -> 94.8%` Energy Need (`arXiv:2609.03294`):**
   - *Published fact:* Flat open-loop rollout accuracy collapses over long horizons (Visual *AntMaze* `18%` flat vs. `73%` hierarchical `H-JEPA`), and differentiable trajectory optimization through frozen `LeWM` requires `LEAP`'s terminal-window state energy (`+17.3 pp`).
   - *3-Axiom cause (Theorem J3 + `META_THEORY.md` §3.2):* When off-manifold normal Jacobian singular values satisfy $\gamma_\perp > 1$, valid horizon scales only **logarithmically** in $1/\delta_{\mathrm{step}}$:
     $$T_{\mathrm{valid}} \approx \frac{\ln\!\big(1 + \varepsilon(\gamma_\perp - 1)/\delta_{\mathrm{step}}\big)}{\ln \gamma_\perp}.$$
     Even scaling predictor capacity by orders of magnitude to halve $\delta_{\mathrm{step}}$ buys only $\sim \ln 2 / \ln\gamma_\perp$ extra steps. True relief requires driving $\gamma_\perp < 1$ via normal pullback contraction, replacing raw Euclidean $L_2$ with a monotone order-preserving quasimetric, and deploying `[FOLD]` macro-tiers `W_2` gated by `q_safe < 1 - 1/rho` (retained on long-horizon navigation, auto-pruned on contact-aliasing tasks).
5. **Anomaly 5 — `MoP-JEPA`'s `2%–9% -> 85%` Stochastic Cliff & the Latent Collapse–Leakage Dilemma:**
   - *Published fact:* Deterministic single-head predictors collapse to `2%–9%` on stochastic *OGBench*, while `MoP-JEPA` reaches `85%`.
   - *3-Axiom resolution (Surgery 2):* Continuous stochastic latents $z$ reading full $s_y$ suffer fragile $\beta$-KL collapse vs. future leakage, while unfactored `MoP-JEPA` stays exposed to Anomaly 2 distractors. Feeding $z$'s inference head **only the orthogonal innovation residual** $r_y = s_y - \widehat{P}_{\mathrm{det}}(s_x, a)$ through a **physically bit-capped discrete codebook** $C(M_z) = \log_2 M_z \in \{1, 2\}\text{ bits}$ inside the causal quotient (`OrthoBit-CQ-JEPA`) eliminates future leakage and collapse simultaneously without tuning continuous $\beta$.
6. **Anomaly 6 — Silent "Artifact Sphere-Filling" & `DINO-WM` vs. `V-JEPA 2` Split (`arXiv:2512.24497`, `λ-JEPA`):**
   - *Published fact:* Training loss and isotropic spectrum (`SIGReg`/`RankMe`) can improve even as true causal readability decays, and spatial vs. temporal encoders split across tasks.
   - *3-Axiom resolution (Surgery 4):* Monitor a tiny orthogonal dark-box pool of `8–16` causal trajectories tracking pairwise rank inversion rate $\hat{p}_{\mathrm{inv}}$ for early stopping, and separate orthogonal flows via $\otimes$ factorization.

---

## 3. Direct Mapping from Published Anomalies to Local Probes (`exp_j1`–`exp_j4`)

| Published Anomaly & Surgery | Local controlled probe | Low-Compute Transfer to Frozen Foundation JEPAs (`LeWM` / `V-JEPA 2`) |
| :--- | :--- | :--- |
| Anomalies 1–4; Surgeries 1 & 3a (`do`-Hankel $\mathbf{G}_H^{\mathrm{do}}$ + $\gamma_\perp < 1$ pullback) | `exp_j1_exact_theory_verification.py`: Exact $\mathbf{G}_1$ vs $\mathbf{G}_5$ capture of $(v,q,\nu)$, exact $\gamma_\parallel/\gamma_\perp$, shifted CEM & gradient-MPC hallucination. | Zero-retraining $\mathbf{G}_H^{\mathrm{do}}$ plug-in (seconds of forward passes on frozen `LeWM`/`V-JEPA 2-AC`, zero state labels). |
| Anomaly 2 (`92% -> 16.9%` pixel distractor cliff without paired views); Surgeries 1 & 3a | `exp_j2_visual_pixel_jepa_planning.py`: 4-layer CNN on $6\times 32\times 32$ RGB (`83.4%` distractor pixel variance); Test A (same bg) vs Test B (shifted bg). | Freeze visual backbone; fine-tune lightweight factorized projector + pullback-damped predictor head on a single GPU. |
| Anomalies 4 & 5; Surgeries 2 & 3b (Ortho-Innovation Bit-Cap $z$ + Adaptive `W_2` $q_{\mathrm{safe}}$ Gate + Quasimetric) | `exp_j3_ortho_bitcap_and_adaptive_tower.py`: Part A adaptive `W_2` kept on `T=24` nav yet auto-pruned on contact push + monotone quasimetric; Part B `OrthoBit-CQ-JEPA` vs `S-JEPA` leakage & `MoP-JEPA`. | Plug 1–2 bit residual codebook & `q_safe`-gated macro-subgoal tier onto frozen `H-JEPA` / `LeWM`. |
| Anomaly 6 & Compute Wall; Surgery 4 (12-Traj $\hat{p}_{\mathrm{inv}}$ Early-Stop + `CausStdLib` Tower) | `exp_j4_anchor_earlystop_and_causstdlib.py`: Part A catching silent Artifact Sphere-Filling vs `RankMe`/loss; Part B `M=24` JEPA design search via §4.6 `q_safe`. | Attach 12-traj orthogonal $\hat{p}_{\mathrm{inv}}$ monitor during pretraining and screen predictor hyperparams with zero-planning `L1` probes. |
