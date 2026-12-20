# Track T-P2 (Saved)
Received in conversation at 2026-12-20T03:00:36Z. Key highlights:
- Naive HNN/LNN fail under torque+friction; dissipative PHNN obeys exact energy balance dH/dt = -(d_p H)^T R (d_p H) + u^T G^T (d_p H).
- Explicit RK2 midpoint is NOT symplectic (det=1+h^4/4); implicit midpoint & Verlet (iff omega*dt<=2) ARE symplectic.
- H64-int4 direct quantization BREAKS J (skew_err=0.2390) and R (min_eig=-0.2865 = energy blowup!); factorized J param-free + R=diag(softplus(r0)) + L_q L_q^T gives EXACT 0.0 violation under int4!
- Moreau-Jean contact impulse reset gated by discrete z_c isolates W5 discontinuity (walker 40 substeps/macro-step at ar=4).
- Exact cell bits vs GRU_i8 (4,854,368 b): Monolithic Hybrid PHNN = 1,337,128 b (3.63x smaller -> 11.30M total); Factored K=8 Slot PHNN (Newton 3rd law!) = 206,440 b (23.51x smaller -> 10.17M total).
- Contracts CT-1..CT-5 + hard kill criteria vs DiagSSMCell & GRU_i8.
