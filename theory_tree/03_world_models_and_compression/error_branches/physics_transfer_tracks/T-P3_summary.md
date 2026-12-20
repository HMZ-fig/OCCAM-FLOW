# Track T-P3 (Saved)
Received in conversation at 2026-12-20T02:59:33Z. Key highlights:
- Exact Mori-Zwanzig GLE + Tikhonov slow-manifold bound; memory kernel K(tau) === Kramer history residual in bits.
- Exact C32 Thm B.1: Director-style flat 1-step RSSM rollout gives EXACT 0 certified horizon extension (Delta k_phys* === 0); MUST learn direct L-step slow kernel!
- Exact temporal RG scale cutoff l*(lambda) linking C39 dyadic blocks to L* in {1,2,4,8}, plus chaotic butterfly inversion forcing L*=1.
- Exact Python-verified Two-Timescale RG-RSSM (Dual-DiagSSM, C32 4x8 option, CE-2 worker, beta_interrupt): peak=14,180,624 b (L=4) / 14,193,296 b (L_max=8), deploy=7,160,896 b (-21.5% vs v5.7), latent replay=224.0 b/tr (L=4), MACs H_s=15+H_f=4 = 0.524x v5.7 for 4x physical horizon (2.4-6.0s)!
- Bonus: reacher L=4 macro-rewards 4x denser, strictly above TwoHot 0.3956 floor.
- Exact contracts C1-C5 + 4-part automated fallback kill criterion (L*->1).
