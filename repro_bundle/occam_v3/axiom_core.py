"""Layer 1: Frozen Axiom Kernel for OCCAM-FLOW v3 (pure Python stdlib ONLY).

Strict Architectural Invariant:
  - ZERO non-stdlib imports (no numpy, torch, pymunk, or task modules).
  - ZERO imports from Layer 2 (referee_probe) or Layer 3 (emergent_organs).
  - Contains ONLY the frozen substrate (FlatBitPool + Axiom II synchronous outlet),
    the universal cost/damping/Lindahl ledger (LedgerJ), and the 4 AtomicEdits
    (refine, co_grow, freeze_or_retire, takeover_swap).
"""
from dataclasses import dataclass, field
from fractions import Fraction
import math

UNIT_64 = 1 << 64
LN2 = math.log(2.0)


def int4_packed_bits(n_weights, n_scales=1, scale_bits=8, header_bits=0):
    """Exact bit-accounting formula for packed signed int4 weights + scales + header."""
    nw, ns, sb, hb = int(n_weights), int(n_scales), int(scale_bits), int(header_bits)
    if nw < 0 or ns < 0 or sb < 0 or hb < 0:
        raise ValueError("Bit accounting parameters must be non-negative integers")
    return 4 * nw + ns * sb + hb


def bits_to_wealth(bits):
    """Outward-rounded integer threshold in 2^-64 wealth units for a bit price."""
    if bits <= 0.0:
        return UNIT_64
    lo = math.floor(bits)
    frac = bits - lo
    if frac == 0.0:
        return UNIT_64 << lo
    return math.ceil(math.nextafter(2.0 ** frac, math.inf) * UNIT_64) << lo


def wealth_to_bits(w_int):
    return (math.log2(w_int) - 64.0) if w_int > 0 else -math.inf


def dim_f2(space):
    return len(space).bit_length() - 1


def span_f2(*rows):
    forms = {0}
    for r in rows:
        forms |= {x ^ int(r) for x in forms}
    return frozenset(forms)


def subspaces_f2(ambient):
    vecs = sorted(v for v in ambient if v)
    spaces = {frozenset((0,))}
    layer = list(spaces)
    while layer:
        nxt = {
            s | frozenset(x ^ v for x in s)
            for s in layer
            for v in vecs
            if v not in s
        } - spaces
        spaces |= nxt
        layer = list(nxt)
    return spaces


def gf2_insert(basis, vec):
    v = int(vec)
    while v:
        p = v.bit_length() - 1
        if p in basis:
            v ^= basis[p]
        else:
            basis[p] = v
            return True
    return False


def check_coarse_mean(cond_dists, detail_probs, old_dist, tol=1e-9):
    """BEHAVIORAL_RESOLUTION.md: KL(bar_p || Q) <= tol while permitting MI(D;B) > 0."""
    bp = [
        sum(w * p[y] for w, p in zip(detail_probs, cond_dists))
        for y in range(len(old_dist))
    ]
    kl = sum(
        b * math.log2(b / max(1e-300, q))
        for b, q in zip(bp, old_dist)
        if b > 1e-15
    )
    mi = sum(
        w * p[y] * math.log2(p[y] / max(1e-300, bp[y]))
        for w, p in zip(detail_probs, cond_dists)
        for y in range(len(old_dist))
        if w > 0.0 and p[y] > 1e-15
    )
    return (kl <= tol), max(0.0, kl), max(0.0, mi)


@dataclass
class FlowRecord:
    """Untyped resident in FlatBitPool (zero hardcoded neural/layer architecture)."""
    rid: str
    bits: int
    tier: str = "activation"
    state: object = None
    pending_returns: list = field(default_factory=list)
    delay: int = 0
    active: bool = True
    frozen: bool = False
    payload: object = None


@dataclass
class EditResult:
    ok: bool
    edit: str
    reason: str
    details: dict = field(default_factory=dict)


class FlatBitPool:
    """Axiom II Substrate: flat untyped bit pool with synchronous outlet D_out."""

    def __init__(self, capacity_bits, outlet_bits):
        self.capacity_bits = int(capacity_bits)
        self.outlet_bits = int(outlet_bits)
        if self.capacity_bits < 0 or self.outlet_bits < 0:
            raise ValueError("capacity_bits and outlet_bits must be non-negative")
        self.records = {}
        self.tick = 0
        self.total_evicted_bits = 0
        self.log = []

    @staticmethod
    def int4_bits(n_weights, n_scales=1, scale_bits=8, header_bits=0):
        return int4_packed_bits(n_weights, n_scales, scale_bits, header_bits)

    @property
    def used_bits(self):
        return sum(r.bits for r in self.records.values())

    @property
    def free_bits(self):
        return self.capacity_bits - self.used_bits

    def assert_invariants(self):
        if self.used_bits > self.capacity_bits:
            raise AssertionError(
                f"FlatBitPool invariant broken: used={self.used_bits} > cap={self.capacity_bits}"
            )
        for rid, rec in self.records.items():
            if rec.bits < 0 or rec.rid != rid:
                raise AssertionError(f"Corrupted FlowRecord for {rid}")
        return True

    def can_commit(self, add_records=(), evict_ids=(), deferred_evict_ids=()):
        if deferred_evict_ids:
            return False, "deferred_deletion_rejected"
        ev = set(evict_ids)
        if any(eid not in self.records for eid in ev):
            return False, "missing_evict_id"
        if any(int(r.bits) < 0 for r in add_records):
            return False, "negative_bits_rejected"
        aids = [r.rid for r in add_records]
        if len(aids) != len(set(aids)) or any(
            (rid in self.records and rid not in ev) for rid in aids
        ):
            return False, "duplicate_rid"
        ev_b = sum(self.records[eid].bits for eid in ev)
        if ev_b > self.outlet_bits:
            return False, "outlet_exceeded"
        add_b = sum(int(r.bits) for r in add_records)
        if self.used_bits - ev_b + add_b > self.capacity_bits:
            return False, "capacity_exceeded"
        return True, "ok"

    def commit(self, add_records=(), evict_ids=(), deferred_evict_ids=()):
        ok, why = self.can_commit(add_records, evict_ids, deferred_evict_ids)
        if not ok:
            return False, why
        ev_set = set(evict_ids)
        ev_b = sum(self.records[eid].bits for eid in ev_set)
        for eid in ev_set:
            del self.records[eid]
        for rec in add_records:
            self.records[rec.rid] = rec
        self.tick += 1
        self.total_evicted_bits += ev_b
        self.assert_invariants()
        self.log.append(
            (
                self.tick,
                tuple(r.rid for r in add_records),
                tuple(sorted(ev_set)),
                self.used_bits,
                ev_b,
            )
        )
        return True, "ok"


@dataclass(frozen=True)
class CoFundResult:
    admitted: bool
    total_pledge: Fraction
    cap_cost: Fraction
    surplus: Fraction
    shares: dict


class CoFundEscrow:
    """Exact Fraction Lindahl multi-flow escrow accumulator (h3)."""

    def __init__(self, cap_cost):
        self.cap_cost = Fraction(cap_cost)
        if self.cap_cost <= 0:
            raise ValueError("cap_cost must be positive")
        self.pledges = {}
        self.triggered = False
        self.result = None

    def pledge(self, flow_id, amount):
        amt = Fraction(amount)
        if amt < 0:
            raise ValueError("pledge amount must be non-negative")
        if self.triggered:
            return self.result
        self.pledges[flow_id] = self.pledges.get(flow_id, Fraction(0)) + amt
        res = LedgerJ.lindahl_cofund(self.pledges, self.cap_cost)
        if res.admitted:
            self.triggered = True
            self.result = res
        return res


class LedgerJ:
    """Axiom III Ledger: J(C; D) 3-zone Growth/Hysteresis/Apoptosis,
    hierarchical finite damping (b_topo >> b_act > 0), and Lindahl co-funding.
    """

    def __init__(self, c=1.0, a=0.0, b_act=0.5, b_topo=8.0, allow_degenerate=False):
        self.c = float(c)
        self.a = float(a)
        self.b_act = float(b_act)
        self.b_topo = float(b_topo)
        if not allow_degenerate:
            if not (0.0 < self.b_act < self.b_topo < math.inf):
                raise ValueError(
                    "Hierarchical finite damping requires 0 < b_act < b_topo < inf"
                )
        else:
            if self.b_act < 0.0 or self.b_topo < 0.0 or not math.isfinite(self.b_topo):
                raise ValueError("Damping constants must be finite and non-negative")

    def damping(self, tier="activation"):
        return self.b_topo if tier == "topology" else self.b_act

    def cost(self, h_c, h_y_given_c, weights, h_d_given_c=0.0, h_d=0.0, tier="activation"):
        b = self.damping(tier)
        return (
            (self.c + self.a) * h_c
            + sum(w * hy for w, hy in zip(weights, h_y_given_c))
            + (self.a + b) * h_d_given_c
            - self.a * h_d
        )

    def saving(self, h_c, h_y_given_c, h_d_given_c, h_d, weights, h_y_given_d, tier="activation"):
        return self.cost(h_d, h_y_given_d, weights, 0.0, h_d, tier=tier) - self.cost(
            h_c, h_y_given_c, weights, h_d_given_c, h_d, tier=tier
        )

    def zone(self, reuse_u, stored=False, tier="activation"):
        """Exact SHARED_MEMORY.md 3-zone Growth / Hysteresis / Apoptosis decision."""
        b = self.damping(tier)
        if reuse_u > self.c + self.a:
            return "GROW", True
        if reuse_u < self.c - b:
            return "APOPTOSIS", False
        return "HYSTERESIS", bool(stored)

    def persistence_threshold(self, horizon=24, tier="topology"):
        """Exact finite-damping persistence boundary p_stay*(b/a) = 1 - 1 / (H*(1 + b/a))."""
        b = self.damping(tier)
        if self.a <= 0.0:
            return 1.0 - 1.0 / max(1.0, float(horizon))
        return 1.0 - 1.0 / (float(horizon) * (1.0 + b / self.a))

    def subspace_cost(self, c_space, readers, old_space=None, tier="activation"):
        old = span_f2() if old_space is None else old_space
        return self.cost(
            dim_f2(c_space),
            [dim_f2(u) - dim_f2(u & c_space) for u, _ in readers],
            [w for _, w in readers],
            dim_f2(old) - dim_f2(old & c_space),
            dim_f2(old),
            tier=tier,
        )

    def principal_tower(self, readers, old_space=None, tier="activation"):
        b = self.damping(tier)
        aug = [(u, Fraction(w).limit_denominator(10**9)) for u, w in readers if w > 0]
        if old_space is not None and dim_f2(old_space) > 0 and (self.a + b) > 0:
            aug.append((old_space, Fraction(self.a + b).limit_denominator(10**9)))
        amb = span_f2(*[v for u, _ in aug for v in u if v])
        spaces = subspaces_f2(amb)
        val = {s: sum(w * dim_f2(s & u) for u, w in aug) for s in spaces}
        cur, tower = span_f2(), []
        while cur != amb:
            dens = {
                s: (val[s] - val[cur]) / (dim_f2(s) - dim_f2(cur))
                for s in spaces
                if s > cur
            }
            top = max(dens.values())
            nxt = max((s for s, d in dens.items() if d == top), key=len)
            tower.append((cur, nxt, top))
            cur = nxt
        return tower

    def completion_density(self, vec, readers, old_space=None, tier="activation"):
        return next(
            (
                lam
                for prev, nxt, lam in self.principal_tower(readers, old_space, tier=tier)
                if vec in nxt and vec not in prev
            ),
            Fraction(0),
        )

    def optimal_subspace(self, readers, old_space=None, cap_bits=None, tier="activation"):
        old = span_f2() if old_space is None else old_space
        amb = span_f2(
            *([v for u, _ in readers for v in u if v] + [v for v in old if v])
        )
        cands = [
            s for s in subspaces_f2(amb) if cap_bits is None or dim_f2(s) <= cap_bits
        ]
        costs = {s: self.subspace_cost(s, readers, old, tier=tier) for s in cands}
        best_c = min(costs.values())
        ties = [s for s, c_val in costs.items() if abs(c_val - best_c) <= 1e-12]
        chosen = old if old in ties else min(ties, key=lambda s: (dim_f2(s), sorted(s)))
        return chosen, best_c

    @staticmethod
    def lindahl_cofund(pledges, cap_cost):
        """Exact Fraction Lindahl Co-Funded multi-flow cost splitting (h3)."""
        cap = Fraction(cap_cost)
        items = (
            list(pledges.items())
            if isinstance(pledges, dict)
            else [(i, v) for i, v in enumerate(pledges)]
        )
        frac_pledges = [(fid, Fraction(v)) for fid, v in items if Fraction(v) > 0]
        total = sum((v for _, v in frac_pledges), Fraction(0))
        surplus = total - cap
        if total <= cap or cap <= 0:
            return CoFundResult(False, total, cap, surplus, {})
        shares = {fid: cap * v / total for fid, v in frac_pledges}
        assert sum(shares.values(), Fraction(0)) == cap
        assert all(shares[fid] < v for fid, v in frac_pledges)
        return CoFundResult(True, total, cap, surplus, shares)

    @staticmethod
    def certified_empowerment_value(b_rate, horizon, hazard=0.0, tau=0, sigma=1.0, cost_k=0.0):
        surv, tot = float(sigma), 0.0
        seq = not isinstance(hazard, (int, float))
        for t in range(tau, horizon):
            tot += surv * b_rate
            surv *= max(0.0, 1.0 - (hazard[t] if seq else hazard))
        return tot - float(cost_k)


class AtomicEdits:
    """Layer 1 Atomic Edit Primitives: refine, co_grow, freeze_or_retire, takeover_swap.

    Decoupled strictly from Layer 2 concrete classes (accepts referee certification booleans).
    """

    def __init__(self, pool, ledger):
        self.pool = pool
        self.ledger = ledger

    @staticmethod
    def _gate(edit, saving, ref_ok):
        if saving is not None and saving <= 0.0:
            return EditResult(False, edit, "ledger_rejected", {"saving": saving})
        if not ref_ok:
            return EditResult(False, edit, "referee_uncertified")
        return None

    def refine(self, new_record, coarse_mean_check=None, ledger_saving=None, referee_ok=True):
        if coarse_mean_check is not None:
            chk = coarse_mean_check(new_record, self.pool)
            if not (chk[0] if isinstance(chk, tuple) else bool(chk)):
                return EditResult(False, "Refine", "coarse_mean_violation")
        gate = self._gate("Refine", ledger_saving, referee_ok)
        if gate is not None:
            return gate
        ok, why = self.pool.commit([new_record])
        return EditResult(
            ok,
            "Refine",
            why,
            {"rid": new_record.rid, "used_bits": self.pool.used_bits},
        )

    def co_grow(
        self,
        bundle_records,
        evict_ids=(),
        ledger_saving=None,
        referee_ok=True,
        deferred_evict_ids=(),
        cofund_pledges=None,
        cofund_cap=None,
    ):
        if not bundle_records:
            return EditResult(False, "CoGrow", "empty_bundle")
        cofund_info = None
        if cofund_pledges is not None and cofund_cap is not None:
            cf = self.ledger.lindahl_cofund(cofund_pledges, cofund_cap)
            if not cf.admitted:
                return EditResult(
                    False,
                    "CoGrow",
                    "cofund_insufficient",
                    {"total_pledge": float(cf.total_pledge), "cap_cost": float(cf.cap_cost)},
                )
            cofund_info = {
                "surplus": float(cf.surplus),
                "n_flows": len(cf.shares),
            }
        gate = self._gate("CoGrow", ledger_saving, referee_ok)
        if gate is not None:
            return gate
        ok, why = self.pool.commit(bundle_records, evict_ids, deferred_evict_ids)
        details = {"rids": [r.rid for r in bundle_records], "used_bits": self.pool.used_bits}
        if cofund_info is not None:
            details["cofund"] = cofund_info
        return EditResult(ok, "CoGrow", why, details)

    def freeze_or_retire(
        self,
        rid,
        frozen_record=None,
        reuse_u=None,
        tier=None,
        referee_refuted=False,
        state_handoff_fn=None,
        autonomous_update_fn=None,
    ):
        """Freeze a plastic record into a compact execution kernel OR retire via Apoptosis/R."""
        if rid not in self.pool.records:
            return EditResult(False, "FreezeOrRetire", "missing_rid")
        old_rec = self.pool.records[rid]
        rec_tier = old_rec.tier if tier is None else tier
        if frozen_record is not None and not referee_refuted:
            if frozen_record.bits > old_rec.bits:
                return EditResult(
                    False,
                    "FreezeOrRetire",
                    "freeze_must_not_expand_bits",
                    {"old_bits": old_rec.bits, "frozen_bits": frozen_record.bits},
                )
            frozen_record.frozen = True
            return self.takeover_swap(
                add_records=[frozen_record],
                evict_ids=[rid],
                state_handoff_fn=state_handoff_fn,
                autonomous_update_fn=autonomous_update_fn,
                referee_ok=True,
            )
        # Retirement path: permitted iff refuted by R OR in LedgerJ Apoptosis zone
        if not referee_refuted:
            if reuse_u is None:
                return EditResult(False, "FreezeOrRetire", "missing_reuse_or_refutation")
            zone_name, keep = self.ledger.zone(reuse_u, stored=True, tier=rec_tier)
            if keep:
                return EditResult(
                    False,
                    "FreezeOrRetire",
                    "damping_hysteresis_retained",
                    {"zone": zone_name, "tier": rec_tier, "reuse_u": reuse_u},
                )
        if len(old_rec.pending_returns) > 0 and state_handoff_fn is None:
            return EditResult(
                False,
                "FreezeOrRetire",
                "missing_state_handoff",
                {"pending": len(old_rec.pending_returns)},
            )
        ok, why = self.pool.commit([], [rid])
        return EditResult(
            ok,
            "FreezeOrRetire",
            why,
            {
                "retired": rid,
                "tier": rec_tier,
                "referee_refuted": bool(referee_refuted),
                "used_bits": self.pool.used_bits,
            },
        )

    def takeover_swap(
        self,
        add_records,
        evict_ids,
        state_handoff_fn=None,
        autonomous_update_fn=None,
        endpoint_err_fn=None,
        eps=0.0,
        ledger_saving=None,
        referee_ok=True,
        deferred_evict_ids=(),
    ):
        ok, why = self.pool.can_commit(add_records, evict_ids, deferred_evict_ids)
        if not ok:
            return EditResult(False, "TakeoverSwap", why)
        gate = self._gate("TakeoverSwap", ledger_saving, referee_ok)
        if gate is not None:
            return gate
        ev_set = set(evict_ids)
        evicted = [self.pool.records[eid] for eid in dict.fromkeys(evict_ids)]
        err = 0.0
        if endpoint_err_fn is not None:
            err = float(endpoint_err_fn(add_records, evicted))
            if err > float(eps) + 1e-12:
                return EditResult(
                    False, "TakeoverSwap", "endpoint_error_exceeded", {"err": err, "eps": eps}
                )
        tot_pend = sum(len(r.pending_returns) for r in evicted)
        if state_handoff_fn is None and tot_pend > 0:
            return EditResult(
                False, "TakeoverSwap", "missing_state_handoff", {"pending": tot_pend}
            )
        staged = (
            list(add_records)
            if state_handoff_fn is None
            else list(state_handoff_fn(add_records, evicted))
        )
        if sum(len(r.pending_returns) for r in staged) < tot_pend:
            return EditResult(
                False, "TakeoverSwap", "dropped_pending_returns", {"expected": tot_pend}
            )
        post_view = {
            **{k: v for k, v in self.pool.records.items() if k not in ev_set},
            **{r.rid: r for r in staged},
        }
        if autonomous_update_fn is not None and not autonomous_update_fn(staged, post_view):
            return EditResult(False, "TakeoverSwap", "autonomous_update_failed")
        ok, why = self.pool.commit(staged, evict_ids)
        return EditResult(
            ok,
            "TakeoverSwap",
            why,
            {
                "added": [r.rid for r in staged],
                "evicted": list(evict_ids),
                "endpoint_err": err,
                "handed_pending": tot_pend,
                "used_bits": self.pool.used_bits,
                "residual": sorted(
                    k for k in self.pool.records if k not in {r.rid for r in staged}
                ),
            },
        )
