# Track T-E3 (Saved): 3-Layer GPU Architecture Re-Unification (`v5.8` Layered Blueprint)
Received from subagent `e602b462-c96f-4021-8445-2b19cbb2c778` at 2026-12-20T04:15:13Z.

## 1. Exact Coupling Audit (`v5.7` Monolith -> 4 Bugs B1..B4)
- **B1 (`log_sigma_x` in `wm_opt`):** `dL/d(log_sigma_x) ~ O(10^4)` crushes trunk grads `~100x` under `clip_grad_norm_(100.0)` -> Fix: closed-form `@torch.no_grad()` EMA MLE outside `wm_opt`.
- **B2 (`alpha_g` fp32 vs 16b billing):** `count_rssm_v57_bits` bills `alpha_g` at `16b` (top-level only) while `IntForwardSTEContext` leaves `alpha_g` fp32 -> Fix: `L1` recursively snaps ALL billed 16b params (including nested `DiagSSMCell.alpha_g` & PHNN raw vectors) to fp16 in STE & deploy (`0.0` PTQ gap).
- **B3 (`shift_detector` 10-upd polling & no `mark_adapted()`):** Fix: `L2A` `OnlineShiftDetectorV58` runs every update on `sample_recent_rgb(window=1024)` + re-arms via `mark_adapted()`.
- **B4 (`adapt_shift_residual` samples stale full buffer):** Fix: `L1` ring-tail `sample_recent_rgb(window=2048)` used by `L3` shift adaptation (`0.0` base drift).

## 2. 4-Module Layered Architecture (`L1 <- L2A <- L2B <- L3`, <200 LOC each, `v5.7` Frozen)
- `l1_kernel.py` (~150 LOC): `FlatBitPool`, `MinimalKernelInvariantChecker`, `count_v58_bits`, `UnifiedIntForwardSTEContext`, `sample_recent_rgb`, `unbilled_train_state_report`.
- `l2a_flow_auditor.py` (~170 LOC, strictly `@torch.no_grad()`): `PatchRIPrFirewall16`, `FlowDiagnosticProbe`, `OnlineShiftDetectorV58`, `ShadowTakeoverAuditor` (Ville e-process + Residual Sentinel) -> frozen `AuditSignal`.
- `l2b_flow_engines.py` (~190 LOC): `V58FlowWorldModel` wrapping frozen `v5.7` + pluggable `PatchSpectralNLL` (EMA MLE `log_sigma`), `DualDiagSSMCore`, `PriorLoRAEnsemble`, `HybridPortHamiltonianCell`, `DiagSSMRTRLState`, `SymDiscoveryGate`.
- `l3_evolution_organs.py` (~180 LOC): `V58EvolutionController` (`FlowTakeoverTree` + `OrganBank` + `FixedShareOrganRouter` + `SelfMonitorOrgan`).

## 3. Exact `16M`-Bit Budget Table (`act_dim=6`)
- `v5.7 16m_i8gru`: `14,818,896 b` peak (`1,181,104` margin), `9,118,944 b` deploy.
- `v5.8-Core` (`16m_i8gru` + Spec + Sym + BOED + ShiftRes): **`15,523,032 b`** (`476,968` margin), `9,565,352 b` deploy.
- `v5.8-SSM-Full` (`16m_ssm` + DualSSM + Spec + Sym + BOED + ShiftRes): **`13,651,672 b`** (`2,348,328` margin), `6,757,896 b` deploy.
- `v5.8-PHNN` (`d=128` + Spec + Sym + BOED + ShiftRes): **`11,179,320 b`** (`4,820,680` margin), `5,221,640 b` deploy.
- `v5.8-RTRL` (post-evict latent + `h=384, B=1, fp16`): **`15,798,432 b`** (`201,568` margin), `6,329,568 b` deploy.
- Unbilled AdamW master (`96 b/param`): `16m_i8gru = 251.45 Mb` (`31.43 MB`), `v5.8-Core` adds `+14.2 Mb` (`0 b` for EMA MLE `PatchSpectralNLL`); T4 peak VRAM `< 1.9 GB` (`< 13%`).

## 4. Static AST Boundary Contracts & 4-Gate T4 A/B Test
- AST downward DAG `L1 <- L2A <- L2B <- L3`, zero `.backward()`/`optim` in `L2A`, Zero-GT ban, `[Theory: ...]` docstrings, `git diff latent_wm_6dof_v57/` empty.
- Minimal 1-run T4 A/B test (`100K` env steps, unannounced shift at `60K`) verifying B1..B4 pass/kill gates.
