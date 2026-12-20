# Can an impulse outlive the command?

[Finite cut](../../Meta/META_THEORY.md#21-three-axioms) · [Coupling](ARCHITECTURE.md) · [S4 experiment](../checks/mechanisms/exp_gfwm_s4_mitosis_lifecycle.py) · [Core](../model/growing_flow_world_model.py)

## An exact obstruction

Hold the current optical state x, genes and action fixed. The original shared kernel computes a drive \(d_0=f(x_0,a)\), gates and matrices depending only on x and genes, and a local drift \(b_i(x_i,v_i)\). Its peer prediction has the form
\[
 \hat x_i'=x_i+b_i(x_i,v_i)+
 \left(A_{i0}+\sum_{j\ne 0,i}A_{ij}A_{j0}\right)d_0 .
\]
For another peer j, \(\partial\hat x_i'/\partial v_j=0\) for **all** parameters. This is true even when a zero command produces nonzero drive. Changing the number of hidden units preserves the obstruction. S4 fitted a two-flow recoil test and checked additional births. Those observations do not test this derivative.

Construct paired histories with identical x and receiver velocity, differing in the source velocity, with no further command. Write \(Y^+,Y^-\) for the next receiver observations and use the mean squared Euclidean error across both branches. A shared prediction p incurs
\[
 \tfrac12(\|p-Y^+\|^2+\|p-Y^-\|^2)=
 \left\|p-\tfrac12(Y^++Y^-)\right\|^2+\tfrac14\|Y^+-Y^-\|^2 .
\]
The last term is irreducible in the old interface. A richer definition of x could remove the restriction. The bound applies at the first tick, before positions diverge. The squared error of the predicted *difference* is another diagnostic with a null of predicting zero change.

## Two moments of the same exchange

Take a unit interval with initial velocities w after actuation. For an impulse measure \(dJ_i(s)\) in velocity units,
\[
 v_i'=w_i+\int_0^1dJ_i(s),\qquad
 x_i'=x_i+w_i+\int_0^1(1-s)dJ_i(s).
\]
Integrate the velocity once to obtain the second identity. An impulse J at time s leaves a displacement correction \((1-s)J\). Endpoint positions alone confound strength with timing. For an isolated encounter followed by a free tick the next displacement supplies \(v'\). Then \(J=v'-w\) and \(s=1-\langle x'-x-w,J\rangle/\|J\|^2\) for \(J\ne0\). New forces, non-collinear impulses and observation noise can break this inference. Use more than one frame of supervision. No time label is provided.

**Restricted model.** Test equal inertial mass, frictionless, planar optical motion. Use the root command once in \(w_0\). For every unordered pair use \(r=x_i-x_j,\ u=w_i-w_j\). A shared map of \((\|r\|^2,\langle r,u\rangle,\|u\|^2)\) predicts two numbers \(b_{ij},s_{ij}\) in the unit interval. The network has no contact flags, sizes or simulator constants. Let
\[
 n_{ij}=\frac{r+s_{ij}u}{\|r+s_{ij}u\|},\quad
 d_i=\sum_{j\ne i}b_{ij},\quad
 \lambda_{ij}=\frac{b_{ij}}{\max(1,d_i,d_j)},\quad
 J_{ij}=-\lambda_{ij}n_{ij}n_{ij}^\top u .
\]
Use zero projection at coincidence and a numerical norm floor. Sum \(J_{ij}\) for velocity and \((1-s_{ij})J_{ij}\) for displacement. The incidence projection is a domain assumption, not inferred from the axioms. There is one simultaneous exchange of free velocities. Computing the incident sums and returning them uses an extra local communication round. No newly transferred velocity is propagated across a second contact within the same call. Multiple collisions inside a tick are a real failure case.

**Guarantees.** Exchanging endpoints reverses J and preserves the gate and time, so total momentum is unchanged after the external impulse. Relative coordinates imply translation, orthogonal and constant-velocity covariance. For the realized gates write \(v'=(I-L)w\), with
\[
 0\le w^\top L w=\sum_{i<j}\lambda_{ij}\big[n_{ij}^\top(w_i-w_j)\big]^2
 \le 2\sum_i \|w_i\|^2\sum_{j\ne i}\lambda_{ij}\le 2\|w\|^2 .
\]
The same quadratic bounds hold for any vector with these gates frozen. Thus the symmetric operator has spectrum in \([0,2]\) and outgoing kinetic energy is bounded by incident energy. This controls the speed, not the derivative of the learned map, rollover error or lossless microscopic reversibility. No claim is made for arbitrary masses, spin or active internal processes.

## Smallest test

Use a separate Pymunk experiment with observed optical channels, first learning root binding and growing peers by replay of contact windows from a single root. Fit on single incoming pairs, including misses and powered trials. Test two unseen sets of matched starts. One isolates a passive transfer. The other puts a second downstream body in the path. The incoming velocity changes before the identical frame. Goals, rewards, identity flags, coordinates, velocities, masks and solver metadata are excluded from model input. Use image measurements for future targets. The simulator's role assignment is used only to select the audited recipient after every prediction is frozen.

Compare the old kernel, two moments, one instantaneous exchange, an unconstrained relative pair network, a flat predictor of whitened joint visual features, a static track predictor and free extrapolation. The primary measure is first-receiver error against the paired lower bound. The transfer measure is the difference in the last recipient's response on the unseen chain. Compare against zero response and the best fitted alternatives, with seeds 42, 43 and 44. Require separate evidence for the need for a time estimate and for graph growth. This finite assay isolates an information path and cannot establish general visual world-model performance.

## When the energy bound costs accuracy

Degree normalization reduced four-tick transfer skill relative to the unconstrained sum in all three seeds. The worst-case spectral condition ignores cancellation of impulses. For a proposed sum z of unnormalized exchanges, the exact allowed step from free velocity w on the ray \(w+\beta z\), \(0\le\beta\le1\), obeys
\[
 2\beta\langle w,z\rangle+\beta^2\|z\|^2\le0,\qquad
 \beta_*=\min(1,\max(0,-2\langle w,z\rangle/\|z\|^2))
\]
for nonzero z, with one at zero. This is the closest admissible velocity to the proposed one on that ray. The symmetric exchanges give \(\langle w,z\rangle\le0\). Scaling every exchange by the same factor preserves momentum. It requires a global reduction and may couple otherwise separate groups. Use it as an audit of the price of a local bound. It cannot certify stability of state derivatives.

Stress the same trained laws with two simultaneous incident motions and a stationary third body. Compare the raw sum, local degree cap and the ray limit applied to the same raw weights. Count predicted increases in summed squared speed on the first tick relative to the optically estimated incoming motion. Also measure the receiver's prediction error and four-tick error. Recheck a disjoint chain for collateral effects. Realized speeds at an instant are unavailable to the learner. These diagnostics concern a model constraint, not a measurement of physical heat.
