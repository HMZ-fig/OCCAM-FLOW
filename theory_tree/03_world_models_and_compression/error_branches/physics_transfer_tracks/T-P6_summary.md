# Track T-P6 (Saved)
Received in conversation at 2026-12-20T03:01:06Z. Key highlights:
- Verified exact DiagSSMCell forward-mode RTRL vs PyTorch BPTT (T=32, B=4): fp32 max_rel_err=2.48e-7 (alpha=0) / 3.01e-7 (alpha_std=0.5); fp64 max_rel_err=4.44e-16!
- Non-contractive alpha_g hazard: max|lambda|=1.85 at alpha_std=2.0 -> bound |alpha_g| or set 0.0 for streaming.
- Off-diagonal z->cell RSSM cycle bias (measured T=16): cell cos=0.9979 (rel_l2=6.62%), posterior cos=0.8849 (rel_l2=46.59%!).
- True ALL-IN memory audit: v5.7 = ~16.88G b (14.82M pool + 273-364M AdamW + 1.73G acts + 14.78G RGB replay).
- Compact ALL-IN streaming v5.8 (311.7K p, int16 master + int8 Lion + fp32 RTRL trace + max-tensor grad + 10K coreset + B=1 acts + SM): 12,810,520 b total -> 1,317x SMALLER than v5.7!
- Contracts T1-T5 + 3-arm kill criterion (cartpole 300K, A vs B same-cap BPTT vs C v5.7 16m_ssm).
- Caught tiny v5.7 billing mismatch: alpha_g billed at 16b while kept fp32 in IntForwardSTEContext.
