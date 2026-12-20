"""Layer 2B Morphogen Developmental Induction Fields & Persistent Organ Curriculum Bank.

Pure information-theoretic symmetry-breaking fields derived from Axioms I-III:
  1. HorizonDemandSpectrum (Layer 2B [Adaptive Realization]):
     Multi-horizon primal-dual accuracy pressure w_H across dyadic horizons H in {1,4,16,64}.
  2. DampingSpectrumPool (Layer 2B [Adaptive Realization]):
     Unified continuous damping ladder (fast_state / mid_prior / slow_organ) backed by Layer 1 LedgerJ.
  3. ResidualNicheExcluder (Layer 2B [Adaptive Realization]):
     Orthogonal residual D_res targeting + Layer 2A solve_ripr decoy immunity + Delta-R^2 niche exclusion.
  4. ActionGroupSwitchbackInducer (Layer 2B [Adaptive Realization]):
     Isolated action-group antipodal switchback probing + Layer 2A solve_ripr + Layer 1 CoFundEscrow bundling.
  5. PersistentOrganCurriculumBank (Layer 3 [Emergent Backend]):
     Cross-episode persistent frozen organ store strictly billed inside Layer 1 FlatBitPool.

Zero task-specific templates (no hardcoded CNNs, centroids, or joint equations).
NEVER mutates Layer 1 axiom_core or relaxes Layer 2A red-lines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
from typing import Mapping, Sequence

import numpy as np


def _import_occam_core():
    try:
        from occam_flow.layer1_axiom.axiom_core import CoFundEscrow, FlatBitPool, FlowRecord, LedgerJ, int4_packed_bits
        from occam_flow.layer2a_firewall.referee_probe import solve_ripr
        return CoFundEscrow, FlatBitPool, FlowRecord, LedgerJ, int4_packed_bits, solve_ripr
    except ImportError:
        from occam_v3.axiom_core import CoFundEscrow, FlatBitPool, FlowRecord, LedgerJ, int4_packed_bits
        from occam_v3.referee_probe import solve_ripr
        return CoFundEscrow, FlatBitPool, FlowRecord, LedgerJ, int4_packed_bits, solve_ripr


CoFundEscrow, FlatBitPool, FlowRecord, LedgerJ, int4_packed_bits, solve_ripr = _import_occam_core()


def _deadband(val: float, half_width: float) -> float:
    if val > half_width:
        return val - half_width
    if val < -half_width:
        return val + half_width
    return 0.0


def _build_switching_mirror_rivals(m_actions: int, y_bins: int) -> list[list[list[float]]]:
    """Layer 2A rival family: constant-output + deterministic action-permutation mirrors."""
    rivals: list[list[list[float]]] = []
    if m_actions == 2 and y_bins == 3:
        # Uncontrollable static and flipping decoys (symmetric across antipodal probes m=0,1)
        for p0 in (0.0, 0.25, 0.5, 0.75, 1.0):
            p2 = 1.0 - p0
            rivals.append([[p0, 0.0, p2], [p0, 0.0, p2]])
        rivals.append([[0.5, 0.0, 0.5], [0.5, 0.0, 0.5]])
    return rivals


def _certify_antipodal_channel_ripr(
    probe_signs: np.ndarray,
    signed_deltas: np.ndarray,
    null_margin_bits: float = 0.05,
    min_samples_per_arm: int = 8,
) -> tuple[bool, float, float]:
    """Exact Layer 2A solve_ripr certification of an antipodal (+1/-1) switchback channel.

    Discretizes signed_deltas into 3 ternary bins {-1, 0, +1} relative to robust MAD scale
    and tests whether P(Y | m=+1) vs P(Y | m=-1) strictly separates from the convex hull of
    uncontrollable & symmetric switching-mirror rivals (zero Noisy-TV leakage).
    """
    signs = np.asarray(probe_signs, dtype=np.float64)
    deltas = np.asarray(signed_deltas, dtype=np.float64)
    pos_mask = signs > 0.0
    neg_mask = signs < 0.0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))
    if n_pos < min_samples_per_arm or n_neg < min_samples_per_arm:
        return False, 0.0, 0.0

    d_pos = deltas[pos_mask]
    d_neg = deltas[neg_mask]
    mean_diff = float(np.mean(d_pos) - np.mean(d_neg))
    pooled_std = float(np.sqrt(0.5 * (np.var(d_pos) + np.var(d_neg)) + 1e-12))
    snr = abs(mean_diff) / pooled_std

    # Center at grand median so constant offset cancels, then ternary-quantize
    med = float(np.median(deltas))
    mad = float(np.median(np.abs(deltas - med))) + 1e-9
    thresh = 0.35 * mad

    def _counts(arr: np.ndarray) -> list[float]:
        c0 = float(np.sum(arr < med - thresh))
        c2 = float(np.sum(arr > med + thresh))
        c1 = float(len(arr) - c0 - c2)
        # Jeffreys-like minimal smoothing (0.25) avoids log(0) while preserving exact null B_lambda ~ 0
        tot = len(arr) + 0.75
        return [(c0 + 0.25) / tot, (c1 + 0.25) / tot, (c2 + 0.25) / tot]

    q_mat = [_counts(d_pos), _counts(d_neg)]
    rivals = _build_switching_mirror_rivals(2, 3)
    res = solve_ripr(q_mat, [0.5, 0.5], rivals=rivals, include_indep=True)
    # Finite-sample Wilks/Bonferroni threshold: require certified KL above sampling noise floor
    n_eff = min(n_pos, n_neg)
    finite_sample_floor = max(null_margin_bits, 2.4 / max(1.0, float(n_eff)))
    # Also require opposite-sign or strong directional SNR shift to reject pure variance-change decoys
    certified = (res.b_bits > finite_sample_floor) and (snr > 0.70)
    return bool(certified), float(res.b_bits), float(snr)


class HorizonDemandSpectrum:
    """Layer 2B Morphogen Field 1: Multi-horizon primal-dual accuracy pressure w_H.

    Breaks single-horizon symmetry by maintaining independent primal-dual demand weights across
    a dyadic horizon spectrum H in (1, 4, 16, 64), inducing fast reflex, mid dynamics, and slow
    memory niches without task-specific templates.
    """

    def __init__(
        self,
        horizons: Sequence[int] = (1, 4, 16, 64),
        targets: Mapping[int, float] | None = None,
        eta_w: float = 0.75,
        deadband_delta: float = 0.01,
        w_min: float = 0.25,
        w_max: float = 32.0,
        w_init: float = 1.0,
    ) -> None:
        self.horizons = tuple(int(h) for h in horizons)
        self.targets = {h: float((targets or {}).get(h, 0.05)) for h in self.horizons}
        self.eta_w = float(eta_w)
        self.deadband_delta = float(deadband_delta)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.weights: dict[int, float] = {h: float(w_init) for h in self.horizons}
        self.history: list[dict[int, float]] = []

    def update_errors(self, errors_by_h: Mapping[int, float]) -> dict:
        for h in self.horizons:
            if h not in errors_by_h:
                continue
            err = float(errors_by_h[h])
            excess = _deadband(err - self.targets[h], self.deadband_delta)
            w_next = self.weights[h] + self.eta_w * excess
            self.weights[h] = float(min(self.w_max, max(self.w_min, w_next)))
        self.history.append(dict(self.weights))
        total_w = sum(self.weights.values()) + 1e-12
        priorities = {h: self.weights[h] / total_w for h in self.horizons}
        dominant_h = max(self.horizons, key=lambda h: self.weights[h])
        return {
            "weights": dict(self.weights),
            "priorities": priorities,
            "dominant_horizon": dominant_h,
        }


@dataclass(frozen=True)
class DampingNiche:
    name: str
    a_write: float
    b_evict: float
    min_persistence_ticks: int


class DampingSpectrumPool:
    """Layer 2B Morphogen Field 2: Unified State/Parameter/Organ damping spectrum.

    Eliminates hardcoded State vs Parameter boundaries: every candidate is routed to a geometric
    damping tier (fast_state << mid_prior << slow_organ) and adjudicated by Layer 1 LedgerJ's
    exact 3-zone Growth / Hysteresis / Apoptosis law.
    """

    DEFAULT_NICHES: tuple[DampingNiche, ...] = (
        DampingNiche("fast_state", a_write=0.05, b_evict=0.05, min_persistence_ticks=1),
        DampingNiche("mid_prior", a_write=0.25, b_evict=0.50, min_persistence_ticks=8),
        DampingNiche("slow_organ", a_write=1.00, b_evict=4.00, min_persistence_ticks=32),
    )

    def __init__(
        self,
        niches: Sequence[DampingNiche] | None = None,
        residence_c: float = 0.50,
    ) -> None:
        self.niches = tuple(niches) if niches is not None else self.DEFAULT_NICHES
        self.residence_c = float(residence_c)
        self._ledgers: dict[str, LedgerJ] = {}
        for n in self.niches:
            # Use Layer 1 LedgerJ with b_act = b_evict and strictly larger b_topo for validity
            b_topo = max(n.b_evict + 1.0, n.b_evict * 4.0)
            self._ledgers[n.name] = LedgerJ(
                c=self.residence_c, a=n.a_write, b_act=n.b_evict, b_topo=b_topo
            )

    def select_niche(self, persistence_ticks: int) -> DampingNiche:
        chosen = self.niches[0]
        for niche in self.niches:
            if persistence_ticks >= niche.min_persistence_ticks:
                chosen = niche
        return chosen

    def classify_and_route(
        self,
        reuse_value_u: float,
        persistence_ticks: int,
        stored: bool = False,
        residence_c: float | None = None,
    ) -> dict:
        niche = self.select_niche(persistence_ticks)
        if residence_c is not None and abs(float(residence_c) - self.residence_c) > 1e-12:
            b_topo = max(niche.b_evict + 1.0, niche.b_evict * 4.0)
            ledger = LedgerJ(c=float(residence_c), a=niche.a_write, b_act=niche.b_evict, b_topo=b_topo)
        else:
            ledger = self._ledgers[niche.name]
        zone, keep = ledger.zone(float(reuse_value_u), stored=bool(stored), tier="activation")
        return {
            "niche": niche.name,
            "a_write": niche.a_write,
            "b_evict": niche.b_evict,
            "zone": zone,
            "keep": keep,
            "grow_threshold": ledger.c + ledger.a,
            "apoptosis_threshold": ledger.c - niche.b_evict,
        }


class ResidualNicheExcluder:
    """Layer 2B Morphogen Field 3: Orthogonal residual D_res niche exclusion + Layer 2A RIPr gate.

    Forbids draft organs from re-explaining variance already captured by frozen organs, forcing
    functional orthogonality while blocking Noisy-TV/mirror decoys via Layer 2A solve_ripr.
    """

    def __init__(
        self,
        min_orth_r2_gain: float = 0.12,
        ripr_margin_bits: float = 0.05,
        enforce_ripr: bool = True,
    ) -> None:
        self.min_orth_r2_gain = float(min_orth_r2_gain)
        self.ripr_margin_bits = float(ripr_margin_bits)
        self.enforce_ripr = bool(enforce_ripr)

    def evaluate_candidate(
        self,
        target_y: np.ndarray,
        frozen_pred_y: np.ndarray,
        candidate_pred_res: np.ndarray,
        probe_signs: np.ndarray | None = None,
    ) -> dict:
        y = np.asarray(target_y, dtype=np.float64)
        y_hat_frozen = np.asarray(frozen_pred_y, dtype=np.float64)
        cand_res = np.asarray(candidate_pred_res, dtype=np.float64)

        d_res = y - y_hat_frozen
        var_res = float(np.mean((d_res - np.mean(d_res)) ** 2)) + 1e-12
        var_after = float(np.mean(((d_res - cand_res) - np.mean(d_res - cand_res)) ** 2))
        orth_r2_gain = max(0.0, 1.0 - var_after / var_res)

        if self.enforce_ripr and probe_signs is not None:
            # Certify causal controllability on the orthogonal residual itself!
            ripr_ok, b_bits, snr = _certify_antipodal_channel_ripr(
                probe_signs, d_res, null_margin_bits=self.ripr_margin_bits
            )
        else:
            ripr_ok, b_bits, snr = True, 0.0, 0.0

        admitted = bool(ripr_ok and (orth_r2_gain >= self.min_orth_r2_gain))
        return {
            "admitted": admitted,
            "orth_r2_gain": float(orth_r2_gain),
            "ripr_certified": bool(ripr_ok),
            "b_bits": float(b_bits),
            "snr": float(snr),
            "residual_mse_before": float(np.mean(d_res ** 2)),
            "residual_mse_after": float(np.mean((d_res - cand_res) ** 2)),
        }


class ActionGroupSwitchbackInducer:
    """Layer 2B Morphogen Field 4: Action-subspace switchback empowerment + Layer 1 CoFundEscrow.

    In high-DoF action spaces (e.g. 6-DoF cheetah/run), simultaneously randomizing all actuators
    dilutes per-joint causal SNR by ~1/D_a. Probing one isolated action group g at a time boosts
    local SNR so single-group micro-organs cross the k-chain co-growth valley first, then binds
    co-active micro-organs into a joint macro-organ via Layer 1 CoFundEscrow.
    """

    def __init__(
        self,
        action_dim: int,
        group_size: int = 1,
        probe_amp: float = 0.85,
        ripr_margin_bits: float = 0.05,
        cofund_cap_cost: Fraction = Fraction(2, 1),
    ) -> None:
        self.action_dim = int(action_dim)
        self.group_size = max(1, int(group_size))
        self.probe_amp = float(probe_amp)
        self.ripr_margin_bits = float(ripr_margin_bits)
        self.groups: tuple[tuple[int, ...], ...] = tuple(
            tuple(range(i, min(self.action_dim, i + self.group_size)))
            for i in range(0, self.action_dim, self.group_size)
        )
        self.escrow = CoFundEscrow(cofund_cap_cost)
        self.certified_groups: dict[int, dict] = {}

    def generate_probe_action(self, step: int, active_group: int, sign: int | None = None) -> np.ndarray:
        """Antipodal +u / -u switchback action restricted strictly to active_group."""
        act = np.zeros(self.action_dim, dtype=np.float64)
        s = (1 if (step % 2 == 0) else -1) if sign is None else (1 if sign >= 0 else -1)
        for idx in self.groups[active_group % len(self.groups)]:
            act[idx] = float(s) * self.probe_amp
        return act

    def certify_group_channels(
        self,
        group_id: int,
        probe_signs: np.ndarray,
        obs_deltas: np.ndarray,
        top_k: int = 4,
    ) -> dict:
        """Run Layer 2A solve_ripr on every visual patch/channel for isolated action group_id."""
        deltas = np.asarray(obs_deltas, dtype=np.float64)
        if deltas.ndim == 1:
            deltas = deltas[:, None]
        n_channels = deltas.shape[1]
        certified_list: list[tuple[int, float, float]] = []
        for ch in range(n_channels):
            ok, b_bits, snr = _certify_antipodal_channel_ripr(
                probe_signs, deltas[:, ch], null_margin_bits=self.ripr_margin_bits
            )
            if ok:
                certified_list.append((ch, b_bits, snr))
        certified_list.sort(key=lambda t: (t[1], t[2]), reverse=True)
        selected = certified_list[:top_k]
        if selected:
            best_b = selected[0][1]
            pledge_amt = Fraction(int(round(max(1.0, best_b * 10.0))), 10)
            cofund = self.escrow.pledge(f"group_{group_id}", pledge_amt)
            rec = {
                "group_id": int(group_id),
                "actuators": self.groups[group_id],
                "certified": True,
                "channels": [t[0] for t in selected],
                "b_bits": [t[1] for t in selected],
                "snrs": [t[2] for t in selected],
                "cofund_admitted": bool(cofund.admitted),
            }
            self.certified_groups[group_id] = rec
            return rec
        return {
            "group_id": int(group_id),
            "actuators": self.groups[group_id],
            "certified": False,
            "channels": [],
            "b_bits": [],
            "snrs": [],
            "cofund_admitted": bool(self.escrow.triggered),
        }


@dataclass
class FrozenOrganEntry:
    organ_id: str
    niche: str
    horizon: int
    damping_tier: str
    input_indices: tuple[int, ...]
    action_indices: tuple[int, ...]
    weights_int4: list[int]
    scale: float
    bias: float
    bits_billed: int
    episode_born: int
    reuse_count: int = 0
    frozen: bool = True

    def predict(self, x_vec: np.ndarray) -> float:
        w = np.asarray(self.weights_int4, dtype=np.float64) * float(self.scale)
        return float(np.dot(w, x_vec) + self.bias)


class PersistentOrganCurriculumBank:
    """Layer 3 Cross-Episode Organ Bank strictly metered inside Layer 1 FlatBitPool.

    Eliminates per-episode amnesia: organs certified in episode E persist frozen (zero weight
    drift) into episode E+1 so new episodes grow orthogonal residual organs on top of prior skill.
    """

    def __init__(self, capacity_bits: int = 16384, outlet_bits: int = 4096) -> None:
        self.pool = FlatBitPool(capacity_bits=capacity_bits, outlet_bits=outlet_bits)
        self.organs: dict[str, FrozenOrganEntry] = {}

    @staticmethod
    def quantize_int4(weights: np.ndarray) -> tuple[list[int], float, int]:
        w = np.asarray(weights, dtype=np.float64).ravel()
        max_abs = float(np.max(np.abs(w))) if w.size > 0 else 0.0
        scale = max_abs / 7.0 if max_abs > 1e-12 else 1.0
        q = [int(np.clip(round(float(v) / scale), -7, 7)) for v in w]
        bits = int(int4_packed_bits(len(q), n_scales=1, scale_bits=8, header_bits=16))
        return q, float(scale), bits

    def admit_frozen_organ(
        self,
        organ_id: str,
        niche: str,
        horizon: int,
        damping_tier: str,
        input_indices: Sequence[int],
        action_indices: Sequence[int],
        weights: np.ndarray,
        bias: float,
        episode: int,
    ) -> tuple[bool, str, FrozenOrganEntry | None]:
        if organ_id in self.organs:
            self.organs[organ_id].reuse_count += 1
            return True, "reused_frozen", self.organs[organ_id]
        q, scale, bits = self.quantize_int4(weights)
        rec = FlowRecord(rid=organ_id, bits=bits, tier="topology", frozen=True)
        ok, why = self.pool.commit(add_records=(rec,))
        if not ok:
            return False, why, None
        entry = FrozenOrganEntry(
            organ_id=organ_id,
            niche=niche,
            horizon=int(horizon),
            damping_tier=damping_tier,
            input_indices=tuple(int(i) for i in input_indices),
            action_indices=tuple(int(i) for i in action_indices),
            weights_int4=q,
            scale=scale,
            bias=float(bias),
            bits_billed=bits,
            episode_born=int(episode),
            reuse_count=0,
            frozen=True,
        )
        self.organs[organ_id] = entry
        return True, "admitted_frozen", entry

    def bind_existing_for_episode(self) -> list[str]:
        """Bind-before-grow at episode start: increment reuse counters with 0.0 weight drift."""
        reused = []
        for oid, org in self.organs.items():
            org.reuse_count += 1
            reused.append(oid)
        return reused

    def save_json(self, path: str | Path) -> None:
        data = {
            "capacity_bits": self.pool.capacity_bits,
            "used_bits": self.pool.used_bits,
            "organs": {oid: org.__dict__ for oid, org in self.organs.items()},
        }
        Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "PersistentOrganCurriculumBank":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        bank = cls(capacity_bits=int(raw["capacity_bits"]))
        for oid, d in raw["organs"].items():
            rec = FlowRecord(rid=oid, bits=int(d["bits_billed"]), tier="topology", frozen=True)
            ok, why = bank.pool.commit(add_records=(rec,))
            if not ok:
                raise RuntimeError(f"Failed reloading organ {oid}: {why}")
            bank.organs[oid] = FrozenOrganEntry(
                organ_id=d["organ_id"],
                niche=d["niche"],
                horizon=int(d["horizon"]),
                damping_tier=d["damping_tier"],
                input_indices=tuple(d["input_indices"]),
                action_indices=tuple(d["action_indices"]),
                weights_int4=list(d["weights_int4"]),
                scale=float(d["scale"]),
                bias=float(d["bias"]),
                bits_billed=int(d["bits_billed"]),
                episode_born=int(d["episode_born"]),
                reuse_count=int(d["reuse_count"]),
                frozen=True,
            )
        return bank


class PairedInteractionEscrowProber:
    """Layer 2B [Adaptive Realization] Regime-Aware & Paired-Interaction Prober (INDUCTION_AND_PARTIAL_REFUTE.md Thm A).

    Implements exact Theorem A phase boundaries:
      - Exact rational RIPr blackout threshold f*(D) = Delta_D / (1 + Delta_D)
        where Delta_D = C(D-1, floor((D-1)/2)) / 2^(D-1) (e.g. f*(6) = 5/21).
      - Regime selection: isolated switchback (m=1) when gamma_0 > 1 or f >= f*(D);
        simultaneous probing when gamma_0 < 1 and f < f*(D);
        escalates to paired/subset CoFundEscrow interaction probing on marginal 0-bit residuals
        (curing Theorem A3 signed-XOR / parity blindness while maintaining 0% decoy leakage).
    """

    def __init__(
        self,
        action_dim: int,
        ripr_margin_bits: float = 0.05,
        cofund_cap_cost: Fraction = Fraction(1, 4),
    ) -> None:
        self.action_dim = int(action_dim)
        self.ripr_margin_bits = float(ripr_margin_bits)
        self.escrow = CoFundEscrow(cofund_cap_cost)
        self.certified_pairs: dict[tuple[int, int], dict] = {}

    @staticmethod
    def ripr_blackout_threshold(dim_d: int) -> Fraction:
        d = int(dim_d)
        if d < 1:
            raise ValueError("dim_d must be >= 1")
        delta_d = Fraction(math.comb(d - 1, (d - 1) // 2), 1 << (d - 1))
        return delta_d / (Fraction(1) + delta_d)

    @classmethod
    def select_probe_regime(
        cls,
        dim_d: int,
        snr_gamma0: float,
        censoring_f: float | Fraction,
        marginal_bits_found: float,
    ) -> str:
        if float(marginal_bits_found) <= 1e-6 and int(dim_d) >= 2:
            return "paired_cofund_interaction"
        f_star = float(cls.ripr_blackout_threshold(dim_d))
        if float(censoring_f) >= f_star or float(snr_gamma0) > 1.0:
            return "isolated_switchback"
        return "simultaneous"

    def certify_paired_interactions(
        self,
        actions_mat: np.ndarray,
        obs_deltas: np.ndarray,
        top_k: int = 3,
    ) -> dict:
        """Run Layer 2A solve_ripr over pairwise interaction signs u_i * u_j (i < j)."""
        acts = np.asarray(actions_mat, dtype=np.float64)
        deltas = np.asarray(obs_deltas, dtype=np.float64)
        if deltas.ndim == 1:
            deltas = deltas[:, None]
        n_ch = deltas.shape[1]
        found: dict[tuple[int, int], dict] = {}
        for i in range(self.action_dim):
            for j in range(i + 1, self.action_dim):
                pair_signs = np.sign(acts[:, i] * acts[:, j])
                cert_list: list[tuple[int, float, float]] = []
                for ch in range(n_ch):
                    ok, b_bits, snr = _certify_antipodal_channel_ripr(
                        pair_signs, deltas[:, ch], null_margin_bits=self.ripr_margin_bits
                    )
                    if ok:
                        cert_list.append((ch, b_bits, snr))
                if cert_list:
                    cert_list.sort(key=lambda t: (t[1], t[2]), reverse=True)
                    sel = cert_list[:top_k]
                    pledge_amt = Fraction(int(round(max(1.0, sel[0][1] * 100.0))), 100)
                    cf = self.escrow.pledge(f"pair_{i}_{j}", pledge_amt)
                    rec = {
                        "pair": (i, j),
                        "channels": [t[0] for t in sel],
                        "b_bits": [t[1] for t in sel],
                        "snrs": [t[2] for t in sel],
                        "cofund_admitted": bool(cf.admitted),
                    }
                    found[(i, j)] = rec
                    self.certified_pairs[(i, j)] = rec
        return {
            "certified_pairs": found,
            "num_pairs": len(found),
            "cofund_triggered": bool(self.escrow.triggered),
        }


class CausalRateDistortionSelector:
    """Layer 2B [Adaptive Realization] Unified Vertical-Refinement / Horizontal-Split / Compression Selector.

    Operationalizes the single-knob Causal Rate-Distortion law W*(lambda) with lambda = c / w
    using ONLY port-observable empirical residual gain (world G cancels out identically via
    H(Y|W,U) - H(Y|W',U) = I(Y; W'|W,U)), gated by Layer 2A solve_ripr & ThreeConditionCutAuditor:
      - Efficiency score: eta = Delta_I_causal / (Delta_H + Delta_B_cut)
      - GROW (vertical refinement OR horizontal split): eta > lambda_grow = (c + a) / w
      - HYSTERESIS HOLD: (c - b) / w <= eta <= (c + a) / w
      - COMPRESS / APOPTOSIS: eta < lambda_evict = (c - b) / w
    """

    def __init__(
        self,
        residence_c: float = 1.0,
        a_write: float = 0.20,
        b_evict: float = 0.50,
    ) -> None:
        self.residence_c = float(residence_c)
        self.a_write = float(a_write)
        self.b_evict = float(b_evict)
        self.ledger = LedgerJ(
            c=self.residence_c,
            a=self.a_write,
            b_act=self.b_evict,
            b_topo=max(self.b_evict + 1.0, self.b_evict * 4.0),
            allow_degenerate=(self.b_evict == 0.0),
        )

    @staticmethod
    def port_observable_gain_bits(mse_before: float, mse_after: float, eps: float = 1e-9) -> float:
        """Exact Gaussian-channel port-observable gain 0.5 * log2(var_before / var_after) (G cancels)."""
        v0 = max(eps, float(mse_before))
        v1 = max(eps, float(mse_after))
        return max(0.0, 0.5 * math.log2(v0 / v1))

    @staticmethod
    def score_candidate(
        delta_i_bits: float,
        delta_h_bits: float,
        delta_cut_bits: float,
        ripr_certified: bool,
    ) -> float:
        if not ripr_certified:
            return 0.0
        denom = max(1e-9, float(delta_h_bits) + max(0.0, float(delta_cut_bits)))
        return max(0.0, float(delta_i_bits)) / denom

    def step_sweep(
        self,
        candidates: Sequence[dict],
        active_ids: set[str],
        pressure_w: float,
    ) -> dict:
        """Single-knob sweep at pressure w (effective bit price lambda = c / w).

        Each candidate dict supplies:
          - 'cid': str
          - 'kind': 'horizontal_split' | 'vertical_refine'
          - 'parent_id': str | None (required active before vertical_refine)
          - 'delta_i_bits': float (port-observable gain)
          - 'delta_h_bits': float (bit width cost)
          - 'delta_cut_bits': float (cut bandwidth cost from ThreeConditionCutAuditor)
          - 'ripr_certified': bool (from Layer 2A solve_ripr)
        """
        w = max(1e-9, float(pressure_w))
        lam_grow = (self.residence_c + self.a_write) / w
        lam_evict = max(0.0, (self.residence_c - self.b_evict) / w)
        new_active = set(active_ids)
        admitted: list[str] = []
        pruned: list[str] = []
        scores: dict[str, float] = {}

        # Score all candidates with exact Layer 2A RIPr gating & cut-bandwidth pricing
        for c in candidates:
            eta = self.score_candidate(
                c["delta_i_bits"], c["delta_h_bits"], c.get("delta_cut_bits", 0.0), c["ripr_certified"]
            )
            scores[c["cid"]] = eta

        # 1. Growth pass (greedy highest efficiency per bit+cut crossing lam_grow, respecting parent deps)
        changed = True
        while changed:
            changed = False
            eligible = [
                c for c in candidates
                if c["cid"] not in new_active
                and (c.get("parent_id") is None or c["parent_id"] in new_active)
                and scores[c["cid"]] > lam_grow
            ]
            if eligible:
                best = max(eligible, key=lambda c: scores[c["cid"]])
                new_active.add(best["cid"])
                admitted.append(best["cid"])
                changed = True

        # 2. Compression / Apoptosis pass (evict leaves whose marginal value dropped below lam_evict)
        by_id = {c["cid"]: c for c in candidates}
        children_of: dict[str, set[str]] = {}
        for c in candidates:
            pid = c.get("parent_id")
            if pid is not None:
                children_of.setdefault(pid, set()).add(c["cid"])

        pruning = True
        while pruning:
            pruning = False
            for cid in sorted(list(new_active)):
                if cid not in by_id:
                    continue
                # Only prune leaf organs first (fine before coarse)
                if any(ch in new_active for ch in children_of.get(cid, ())):
                    continue
                if scores[cid] < lam_evict:
                    new_active.remove(cid)
                    pruned.append(cid)
                    pruning = True

        return {
            "pressure_w": w,
            "lambda_grow": lam_grow,
            "lambda_evict": lam_evict,
            "active_ids": sorted(new_active),
            "admitted": admitted,
            "pruned": pruned,
            "scores": scores,
        }
