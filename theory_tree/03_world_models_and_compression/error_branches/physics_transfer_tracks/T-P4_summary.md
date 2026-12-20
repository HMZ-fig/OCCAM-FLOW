# Track T-P4 (Saved)
Received in conversation at 2026-12-20T03:00:34Z. Key highlights:
- Single-MDP training (H(theta_phys)=0) strictly prevents zero-shot CRL extrapolation to unseen (friction=0.25x, gravity=1.40x) — requires >= d_c+1 regimes OR online c_phys/D_res adaptation.
- Global 2D-DCT leaks via Gibbs ringing across NoisyTV mask borders; firewall-aligned patch-local 2D-DCT (P=8, S=8) / 2D-Haar (P=4, S=16) keeps EXACT 0.0 decoy grad, 0 b deployed, +4,096 b train!
- Python-verified AR(1) SNR: P=8 DCT rho=0.95 gives 482.94 nats dot vs 4.98 nats bg (1,222.3x SNR gain, 0.01x flat deflation); P=4 Haar rho=0.95 gives 130.44 nats dot (94.4x SNR gain).
- 3 ops combined (+216,672 b): PatchDCT/Haar (+4,096 b) + SparseCausalFactorHead (+109,936 b) + SlowPhysCtxBayes (+102,640 b, O(1) 512b Bayes pool) = 14,622,832 b total (1.38M b headroom inside 16M!).
- Contracts C13-C15 + single-factor kill criteria.
