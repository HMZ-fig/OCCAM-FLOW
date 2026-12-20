# Track T-P1 (Saved)
Received in conversation at 2026-12-20T03:00:37Z. Key highlights:
- Corrected premise from dm_control XMLs: cheetah has NO bilateral mirror symmetry; walker Z2 is leg-swap (NOT image hflip); ONLY cartpole (hflip, a->-a) and reacher (D4, rot:+I2, refl:-I2) have exact pixel-plane spatial symmetries!
- Exact MDL weight-tying savings on encoder.fc: Z2 = -542,720 b, D4 = -949,760 b.
- Pure coordinate permutation regular rep R[D4]^k commutes identically with LayerNorm/GroupNorm/sigmoid/tanh/SiLU/unimix/KL/257b-LRB at 0 weight bits!
- SymDiscoveryGate (D4\{id}): +27,464 b train (+0.19% -> 14,433,624 b), 0 b deployed, FWER +log2(7)=2.81 b, S1/S2 Ville gates kill E=0, wrong T_a, single-corner NoisyTV, and asymmetric cheetah/walker hflip.
- Contracts C13-C14 + explicit kill rule.
