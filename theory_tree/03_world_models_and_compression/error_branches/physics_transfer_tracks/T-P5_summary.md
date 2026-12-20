# Track T-P5 (Saved)
Received in conversation at 2026-12-20T02:59:08Z. Key highlights:
- 3 v5.7 post-shift bugs: (1) shift_detector observed only every 10 updates; (2) adapt_shift_residual samples uniformly from stale pre-shift buf instead of sample_recent_rgb; (3) sm_dres_adapted latches True forever without mark_adapted().
- Exact Fisher/D-optimal EIG_Laplace = 0.5 ln det(I + Lambda_0^-1 I_F); exact d_a x (6x for cheetah/walker) rank-1 probe gain; exact non-equilibrium Stein substitute for Kubo FDT; exact C33 excursion link.
- Exact NoisyTV immunity: quarantined = 0.000 bits for ALL finite N>=1; unquarantined aleatoric = 0 bits as N->inf (with honest finite-N SGD jitter + state-conditioned TV caveats).
- Exact Python-verified PriorLoRAEnsemble (K=3, int4 group-64): r=8 -> 126,912 b, r=16 -> 253,632 b (fits 16M in ALL modes, 0 extra deployed bits on eviction!).
- Python-verified oscillator: bang-bang beats white noise 3.7x tr(Cov) (+3.71 nats logdet) and beats tanh(N(0,0.6^2)) 5.3x (+5.64 nats).
- Exact contracts C13-C15 + 6-part kill criterion.
