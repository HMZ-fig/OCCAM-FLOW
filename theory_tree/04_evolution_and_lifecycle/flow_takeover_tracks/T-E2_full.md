# Track T-E2 (Saved): Bounded-Error Shadow Takeover & Anti-Spurious-Takeover Evolution Theorem
Received from subagent `a39bb253-0a5e-4815-8fda-5332a5e2ec5b` at 2026-12-20T04:01:53Z.

## Key Theorems & Formulas
1. **Legal Higher-Order Causal Takeover (3 Necessary & Sufficient Conditions):**
   - **(i) `C25` H-Step Dobrushin Tube:** $\mathrm{TV}(\mu_H^{(k)}, \hat\mu_H^{(k+1)}) \le \varepsilon_{\rm take}\Phi_\eta(H) = \varepsilon_{\rm take}\frac{1-\eta^H}{1-\eta} \le \Delta_{\rm safe}$, with $|V_H(\pi; K^{(k)}) - V_H(\pi; \widehat K^{(k+1)})| \le R_{\max}\varepsilon_{\rm take}\sum_{h=1}^H \Phi_\eta(h)$. Raw static pixel MSE fails via 3 counterexamples (NoisyTV dominance, 13-px landmark washout, rank-0 collapse).
   - **(ii) Axiom III Kraft/MDL Bit-Dividend:** $\kappa(c'\mid c) + \Delta B_{\rm model} + N\varepsilon_{\rm take} < N\Delta R_{\rm saved}$, $B(\mathcal{G}_{c'}) + |W_{\rm scr}(c')| \le B_{\rm core}$.
   - **(iii) `C32 Thm B.1` Strict Cross-Scale Non-Degeneracy:** Blind chaining $(\widehat K^{(k)})^L$ telescopes to exact 0 horizon gain; must use direct $L>1$ macro kernel ($\varepsilon_{\rm macro} < \varepsilon^{(k)}\Phi_\eta(L)$), spatial/symmetry quotient ($\Delta B_{\rm model} < 0$), or L2A residual stream $R^{(k)}_t$.
2. **4 Red-Team Defenses:**
   - **Spurious Takeover (`cheetah frz60k`)**: Anti-Spurious Dual-Gate: (G1) $N^{(k)} > N_{\rm refuse}$, $|\hat s_t^{(k)}| \le \delta_{\rm conv}$, $\mathcal{N}(R^{(k)})\mathbf{1}[\mathcal{C}>\tau_{\rm ctrl}] \le \tau_{\rm res}$; (G2) post-G1 Ville e-process certifying $\varepsilon_{\rm take} \le \Delta_{\rm safe}/\Phi_\eta(H)$.
   - **Post-Apoptosis Shift Blindness**: $O(1)$-bit `L2A` Residual Sentinel (`RestartSupermartingaleR` + `C37` private-coin randomized watchdog $p_{\rm wake}$) + Two-Stage Hibernate-before-Apoptose ($\mathbb{E}[\tau_{\rm det}] = O(\frac{\ln(1/\alpha_{\rm shift})}{\delta p_{\rm wake}})$).
   - **Takeover-Revert Thrashing (`T-H6` limit cycles)**: Kraft switching hysteresis $\Delta_{\rm hyst} > |\mathrm{Curl}_{k,k+1}|$ + minimum dwell-time $\tau_{\rm dwell} \ge \lceil\frac{\kappa+\Delta B}{\Delta R_{\rm saved}-\varepsilon_{\rm take}}\rceil$ $\implies N_{\rm sw} \le \lfloor(\mathcal{L}_0-\mathcal{L}_{\min})/\delta_{\min}\rfloor < \infty$.
   - **Wireheading & Forgetting (`C29`+`C38`+`C45`)**: Write-locked $\mathcal{K}_{\min}$, `@no_grad` L2A, immutable `OrganBank` ($\Delta\theta_{\rm bank} \equiv 0$).
3. **4-Phase Lifecycle:** `SHADOW (beta=0)` -> `VILLE_AUDIT (FWER alpha/M)` -> `SOFT_HANDOFF (convex homotopy beta_j=j/M_ramp preserving C25 tube)` -> `HIBERNATE_OR_APOPTOSE_OR_REVERT`.
4. **Contracts `CT-T1..CT-T5` & Kill Criteria `K1..K5`** vs fixed-schedule `v5.7`.
