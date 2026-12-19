"""OCCAM-FLOW v5 — Primitive 2: UnifiedLyapunovLedger (C42) & OrganDAGLedger (C46).

Pure Python stdlib ONLY (`collections`, `dataclasses`, `fractions`, `math`).
Unifies Master Law 1 (C42: 6-term single-shadow-price global Lyapunov potential) and
Master Law 5 (C46: Organ Dependency DAG Picard Min-Cut, Conservative Lindahl Credit Flow,
Cascade-Safe Atomic Edits, and 3-stage NP-hard cap solver for Wall W2).

Author: XiaontOVO
AI Assistance: Gemini 4 Neon (via Antigravity), extending the formal program co-developed
with GPT-6.3 (via Codex).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Mapping, Sequence


def _F(x: int | float | str | Fraction) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(str(x))


# =============================================================================
# PART A — C42: Unified Global Lyapunov Master Ledger (Single Shadow Price)
# =============================================================================


@dataclass(frozen=True)
class LedgerPrices:
    """Explicit physical/task deployment prices (Wall W4 metabolic calibration)."""

    c_rent: Fraction
    a_write: Fraction
    b_evict: Fraction
    w_dist: Fraction
    kappa_comp: Fraction
    t_life: int
    b_core: Fraction
    cap_penalty: Fraction | None = None
    alpha_conf: Fraction = Fraction(1, 20)

    def __post_init__(self) -> None:
        object.__setattr__(self, "c_rent", _F(self.c_rent))
        object.__setattr__(self, "a_write", _F(self.a_write))
        object.__setattr__(self, "b_evict", _F(self.b_evict))
        object.__setattr__(self, "w_dist", _F(self.w_dist))
        object.__setattr__(self, "kappa_comp", _F(self.kappa_comp))
        object.__setattr__(self, "t_life", int(self.t_life))
        object.__setattr__(self, "b_core", _F(self.b_core))
        if self.cap_penalty is not None:
            object.__setattr__(self, "cap_penalty", _F(self.cap_penalty))
        object.__setattr__(self, "alpha_conf", _F(self.alpha_conf))


@dataclass(frozen=True)
class ModuleCandidate:
    """Homogeneous 6-term candidate specification for any heterogeneous organ."""

    module_id: str
    role: str
    h_bits: Fraction
    c_tick: Fraction = Fraction(0)
    c_learn: Fraction = Fraction(0)
    l_emp: Fraction = Fraction(0)
    delta_stat: Fraction = Fraction(0)
    phi_irrev: Fraction = Fraction(0)
    k_imag: int = 0
    k_safe: int | None = None
    c_trans: Fraction = Fraction(0)
    a_override: Fraction | None = None
    b_override: Fraction | None = None

    def __post_init__(self) -> None:
        for attr in ("h_bits", "c_tick", "c_learn", "l_emp", "delta_stat", "phi_irrev", "c_trans"):
            object.__setattr__(self, attr, _F(getattr(self, attr)))
        if self.a_override is not None:
            object.__setattr__(self, "a_override", _F(self.a_override))
        if self.b_override is not None:
            object.__setattr__(self, "b_override", _F(self.b_override))


@dataclass(frozen=True)
class EditDecision:
    accepted: bool
    status: str  # ACCEPT | HOLD_HYSTERESIS | REJECT | CAPACITY_BLOCKED | HORIZON_BLOCKED
    delta_l_total: Fraction | None
    d_edit: Fraction
    delta_j_total: Fraction | None
    h_tot_after: Fraction


class UnifiedLyapunovLedger:
    """Write-locked Master Law 1 (C42) single-shadow-price global Lyapunov coordinator."""

    def __init__(self, prices: LedgerPrices) -> None:
        self.prices = prices

    def potential(
        self,
        state: Mapping[str, ModuleCandidate],
        lambda_t: int | float | Fraction = 0,
        joint_extra_per_tick: int | float | Fraction = 0,
    ) -> Fraction | None:
        p = self.prices
        lam = _F(lambda_t)
        t_life = Fraction(p.t_life)
        h_tot = sum((c.h_bits for c in state.values()), Fraction(0))

        for c in state.values():
            if c.k_safe is not None and c.k_imag > c.k_safe:
                return None

        if h_tot > p.b_core:
            if p.cap_penalty is None:
                return None
            cap_term = p.cap_penalty * (h_tot - p.b_core) / t_life
        else:
            cap_term = Fraction(0)

        total = (p.c_rent / t_life + lam) * h_tot + cap_term + _F(joint_extra_per_tick)
        for c in state.values():
            total += (
                p.kappa_comp * c.c_tick
                + c.c_learn / t_life
                + p.w_dist * (c.l_emp + c.delta_stat)
                + c.phi_irrev
            )
        return total

    def edit_barrier(
        self,
        old_cand: ModuleCandidate,
        new_cand: ModuleCandidate,
        delta_h_in: int | float | Fraction | None = None,
        delta_h_out: int | float | Fraction | None = None,
        c_trans_override: int | float | Fraction | None = None,
    ) -> Fraction:
        p = self.prices
        dh = new_cand.h_bits - old_cand.h_bits
        if delta_h_in is None and delta_h_out is None:
            d_in = dh if dh > 0 else Fraction(0)
            d_out = -dh if dh < 0 else Fraction(0)
        else:
            d_in = _F(0 if delta_h_in is None else delta_h_in)
            d_out = _F(0 if delta_h_out is None else delta_h_out)
            if d_in < 0 or d_out < 0 or (d_in - d_out != dh):
                raise ValueError(
                    f"Axiom-II conservation violated: d_in({d_in}) - d_out({d_out}) != dh({dh})"
                )
        a_eff = p.a_write if new_cand.a_override is None else new_cand.a_override
        b_eff = p.b_evict if old_cand.b_override is None else old_cand.b_override
        c_tr = new_cand.c_trans if c_trans_override is None else _F(c_trans_override)
        return (a_eff * d_in + b_eff * d_out + c_tr) / Fraction(p.t_life)

    def evaluate_edit(
        self,
        state: Mapping[str, ModuleCandidate],
        module_id: str,
        new_cand: ModuleCandidate,
        lambda_t: int | float | Fraction = 0,
        delta_h_in: int | float | Fraction | None = None,
        delta_h_out: int | float | Fraction | None = None,
    ) -> EditDecision:
        old_cand = state[module_id]
        nxt = dict(state)
        nxt[module_id] = new_cand
        h_after = sum((c.h_bits for c in nxt.values()), Fraction(0))
        d_edit = self.edit_barrier(old_cand, new_cand, delta_h_in=delta_h_in, delta_h_out=delta_h_out)

        if new_cand.k_safe is not None and new_cand.k_imag > new_cand.k_safe:
            return EditDecision(False, "HORIZON_BLOCKED", None, d_edit, None, h_after)
        if h_after > self.prices.b_core and self.prices.cap_penalty is None:
            return EditDecision(False, "CAPACITY_BLOCKED", None, d_edit, None, h_after)

        l_old = self.potential(state, lambda_t=lambda_t)
        l_new = self.potential(nxt, lambda_t=lambda_t)
        if l_old is None or l_new is None:
            return EditDecision(False, "CAPACITY_BLOCKED", None, d_edit, None, h_after)

        dl = l_new - l_old
        dj = dl + d_edit
        if dj < 0:
            return EditDecision(True, "ACCEPT", dl, d_edit, dj, h_after)
        if dl < 0:
            return EditDecision(False, "HOLD_HYSTERESIS", dl, d_edit, dj, h_after)
        return EditDecision(False, "REJECT", dl, d_edit, dj, h_after)

    def value_density(
        self, base_cand: ModuleCandidate, upg_cand: ModuleCandidate
    ) -> tuple[Fraction, Fraction, Fraction]:
        """Exact gross value density nu and damped (lambda_grow, lambda_evict) breakpoints."""
        dh = upg_cand.h_bits - base_cand.h_bits
        if dh <= 0:
            raise ValueError("Upgrade candidate must have strictly larger width h_bits")
        p = self.prices
        t_life = Fraction(p.t_life)
        non_bit = lambda c: p.kappa_comp * c.c_tick + c.c_learn / t_life + p.w_dist * (c.l_emp + c.delta_stat) + c.phi_irrev
        saving = non_bit(base_cand) - non_bit(upg_cand)
        nu = saving / dh
        a_eff = p.a_write if upg_cand.a_override is None else upg_cand.a_override
        b_eff = p.b_evict if base_cand.b_override is None else base_cand.b_override
        lam_grow = nu - (p.c_rent + a_eff) / t_life - upg_cand.c_trans / (t_life * dh)
        lam_evict = nu - (p.c_rent - b_eff) / t_life
        return nu, lam_grow, lam_evict

    def clear_shadow_price(
        self,
        module_menus: Mapping[str, Sequence[ModuleCandidate]],
        use_damped_grow: bool = False,
    ) -> dict:
        """Computes ONE clearing shadow price lambda* with zero cross-organ inversions (C42 Thm 2)."""
        tiers: list[tuple[Fraction, str, int, Fraction]] = []
        base_bits = Fraction(0)
        for mid, menu in module_menus.items():
            base_bits += menu[0].h_bits
            for idx in range(1, len(menu)):
                nu, lg, _ = self.value_density(menu[idx - 1], menu[idx])
                score = lg if use_damped_grow else (nu - self.prices.c_rent / Fraction(self.prices.t_life))
                tiers.append((score, mid, idx, menu[idx].h_bits - menu[idx - 1].h_bits))
        tiers.sort(key=lambda t: (-t[0], t[1], t[2]))

        used = base_bits
        chosen = {mid: 0 for mid in module_menus}
        lam_star = Fraction(0)
        for i, (sc, mid, idx, dh) in enumerate(tiers):
            if sc <= 0:
                break
            if used + dh <= self.prices.b_core:
                used += dh
                chosen[mid] = idx
            else:
                prev_sc = tiers[i - 1][0] if i > 0 else sc + Fraction(1)
                lam_star = (sc + prev_sc) / Fraction(2) if prev_sc > sc else sc
                break
        return {
            "lambda_star": lam_star,
            "chosen_tiers": chosen,
            "h_used": used,
            "slack": self.prices.b_core - used,
        }

    @staticmethod
    def audit_finite_sample_refusal(
        n_samples: int, k_bins: int, tv_hat: float, alpha: float = 0.05
    ) -> dict:
        """Exact C38/C42 non-asymptotic RIPr refusal gate."""
        n = int(n_samples)
        k = int(k_bins)
        if n <= 0 or k < 2:
            return {"refused": True, "delta_ripr": float("inf"), "n_refuse": float("inf"), "b_safe": 0.0}
        n_subsets = (1 << k) - 2
        n_refuse = 2.0 * math.log(n_subsets / alpha)
        delta_ripr = math.sqrt(n_refuse / n)
        if delta_ripr >= 1.0 or tv_hat <= delta_ripr:
            return {"refused": True, "delta_ripr": delta_ripr, "n_refuse": n_refuse, "b_safe": 0.0}
        b_safe = ((tv_hat - delta_ripr) ** 2) / (2.0 * math.log(2.0))
        return {"refused": False, "delta_ripr": delta_ripr, "n_refuse": n_refuse, "b_safe": b_safe}


# =============================================================================
# PART B — C46: Organ Dependency DAG Ledger (Picard Min-Cut & Lindahl Flow)
# =============================================================================


@dataclass(frozen=True)
class DAGOrganNode:
    node_id: str
    h_bits: Fraction
    u_direct: Fraction
    c_rent: Fraction = Fraction(1)
    a_write: Fraction = Fraction(1, 2)
    b_evict: Fraction = Fraction(1, 2)

    def __post_init__(self) -> None:
        for attr in ("h_bits", "u_direct", "c_rent", "a_write", "b_evict"):
            object.__setattr__(self, attr, _F(getattr(self, attr)))
        if self.h_bits <= 0:
            raise ValueError(f"DAGOrganNode '{self.node_id}' must have h_bits > 0")


def _edmonds_karp_fraction(
    n_nodes: int,
    edges: Sequence[tuple[int, int, Fraction | None]],
    source: int,
    sink: int,
) -> tuple[Fraction, list[dict[int, Fraction]], set[int]]:
    """Exact Fraction Edmonds-Karp max-flow + canonical min-cut S-side (None = +infinity cap)."""
    # Compute finite sentinel strictly larger than sum of all finite capacities
    inf_cap = sum((cap for _, _, cap in edges if cap is not None), Fraction(0)) + Fraction(1)
    cap_mat: list[dict[int, Fraction]] = [{} for _ in range(n_nodes)]
    flow_mat: list[dict[int, Fraction]] = [{} for _ in range(n_nodes)]

    for u, v, cap in edges:
        c_val = inf_cap if cap is None else cap
        if c_val <= 0:
            continue
        cap_mat[u][v] = cap_mat[u].get(v, Fraction(0)) + c_val
        cap_mat[v].setdefault(u, Fraction(0))
        flow_mat[u].setdefault(v, Fraction(0))
        flow_mat[v].setdefault(u, Fraction(0))

    max_flow = Fraction(0)
    while True:
        parent = [-1] * n_nodes
        parent[source] = source
        q: deque[int] = deque([source])
        while q and parent[sink] == -1:
            u = q.popleft()
            for v, c_uv in cap_mat[u].items():
                if parent[v] == -1 and c_uv - flow_mat[u][v] > 0:
                    parent[v] = u
                    q.append(v)
        if parent[sink] == -1:
            break
        aug: Fraction | None = None
        v = sink
        while v != source:
            u = parent[v]
            rem = cap_mat[u][v] - flow_mat[u][v]
            aug = rem if aug is None or rem < aug else aug
            v = u
        assert aug is not None and aug > 0
        v = sink
        while v != source:
            u = parent[v]
            flow_mat[u][v] += aug
            flow_mat[v][u] -= aug
            v = u
        max_flow += aug

    # Canonical min-cut S-side (reachable from source in residual graph)
    reachable: set[int] = {source}
    q2: deque[int] = deque([source])
    while q2:
        u = q2.popleft()
        for v, c_uv in cap_mat[u].items():
            if v not in reachable and c_uv - flow_mat[u][v] > 0:
                reachable.add(v)
                q2.append(v)
    return max_flow, flow_mat, reachable


class OrganDAGLedger:
    """Write-locked Master Law 5 (C46) Organ Dependency DAG Coordinator."""

    def __init__(
        self,
        nodes: Sequence[DAGOrganNode],
        edges: Sequence[tuple[str, str]],
    ) -> None:
        self.nodes: dict[str, DAGOrganNode] = {n.node_id: n for n in nodes}
        self.order: tuple[str, ...] = tuple(n.node_id for n in nodes)
        self.parents: dict[str, set[str]] = {nid: set() for nid in self.order}
        self.children: dict[str, set[str]] = {nid: set() for nid in self.order}
        for p, c in edges:
            if p == c:
                raise ValueError(f"Self-loop forbidden in OrganDAGLedger: {p}")
            if p not in self.nodes or c not in self.nodes:
                raise ValueError(f"Unknown edge endpoint: {(p, c)}")
            self.parents[c].add(p)
            self.children[p].add(c)
        # Validate acyclicity via Kahn's topological sort
        indeg = {nid: len(self.parents[nid]) for nid in self.order}
        q = deque([nid for nid, d in indeg.items() if d == 0])
        topo: list[str] = []
        while q:
            u = q.popleft()
            topo.append(u)
            for v in self.children[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        if len(topo) != len(self.order):
            raise ValueError("Cycle detected in OrganDAGLedger (must be acyclic DAG)")
        self.topo_order: tuple[str, ...] = tuple(topo)

    def ancestors(self, target_ids: Sequence[str] | set[str]) -> set[str]:
        res: set[str] = set()
        stack = list(target_ids)
        while stack:
            u = stack.pop()
            if u not in res:
                res.add(u)
                stack.extend(self.parents[u])
        return res

    def descendants(self, target_ids: Sequence[str] | set[str]) -> set[str]:
        res: set[str] = set()
        stack = list(target_ids)
        while stack:
            u = stack.pop()
            if u not in res:
                res.add(u)
                stack.extend(self.children[u])
        return res

    def is_ideal(self, subset: set[str]) -> bool:
        return all(self.parents[v] <= subset for v in subset)

    def net_value(self, ideal: set[str], lam: int | float | Fraction = 0) -> Fraction:
        lf = _F(lam)
        return sum((self.nodes[v].u_direct - (self.nodes[v].c_rent + lf) * self.nodes[v].h_bits for v in ideal), Fraction(0))

    def width(self, subset: set[str]) -> Fraction:
        return sum((self.nodes[v].h_bits for v in subset), Fraction(0))

    def solve_picard_closure(self, lam: int | float | Fraction = 0) -> tuple[set[str], Fraction]:
        """Exact Picard s-t Min-Cut optimal dependency-valid order ideal S*(lambda) (C46 Thm 1)."""
        lf = _F(lam)
        idx = {nid: i + 1 for i, nid in enumerate(self.order)}
        src, snk = 0, len(self.order) + 1
        net_edges: list[tuple[int, int, Fraction | None]] = []
        for nid in self.order:
            nd = self.nodes[nid]
            w = nd.u_direct - (nd.c_rent + lf) * nd.h_bits
            if w > 0:
                net_edges.append((src, idx[nid], w))
            elif w < 0:
                net_edges.append((idx[nid], snk, -w))
            for p in self.parents[nid]:
                net_edges.append((idx[nid], idx[p], None))  # +inf upstream dependency arc
        _, _, reach = _edmonds_karp_fraction(snk + 1, net_edges, src, snk)
        s_opt = {nid for nid in self.order if idx[nid] in reach}
        return s_opt, self.net_value(s_opt, lf)

    def compute_parametric_breakpoints(self) -> list[tuple[Fraction, set[str], Fraction]]:
        """Exact Eisner-Severance nested parametric shadow-price breakpoints (C46 Thm 1)."""
        s_lo, _ = self.solve_picard_closure(Fraction(0))
        if not s_lo:
            return []
        lam_hi = max(
            ((nd.u_direct / nd.h_bits) for nd in self.nodes.values()), default=Fraction(0)
        ) + Fraction(1)
        s_hi, _ = self.solve_picard_closure(lam_hi)

        bps: dict[Fraction, set[str]] = {}

        def _recurse(l_a: Fraction, s_a: set[str], l_b: Fraction, s_b: set[str]) -> None:
            diff = s_a - s_b
            if not diff:
                return
            w_diff = self.width(diff)
            val_diff = sum((self.nodes[v].u_direct - self.nodes[v].c_rent * self.nodes[v].h_bits for v in diff), Fraction(0))
            lam_mid = val_diff / w_diff
            if lam_mid <= l_a or lam_mid >= l_b:
                return
            s_mid, _ = self.solve_picard_closure(lam_mid)
            if s_mid == s_a or s_mid == s_b:
                bps[lam_mid] = set(s_a)
                return
            _recurse(l_a, s_a, lam_mid, s_mid)
            _recurse(lam_mid, s_mid, l_b, s_b)

        _recurse(Fraction(0), s_lo, lam_hi, s_hi)
        ordered = sorted(bps.items(), key=lambda kv: kv[0])
        return [(bp, ideal, self.width(ideal)) for bp, ideal in ordered]

    def solve_lindahl_flow(
        self, ideal: set[str], lam: int | float | Fraction = 0
    ) -> dict:
        """Exact Max-Flow/Hall Conservative Lindahl Credit Attribution (C46 Thm 2)."""
        if not self.is_ideal(ideal):
            raise ValueError("solve_lindahl_flow requires a dependency-valid order ideal")
        lf = _F(lam)
        sub_order = [nid for nid in self.order if nid in ideal]
        idx = {nid: i + 1 for i, nid in enumerate(sub_order)}
        src, snk = 0, len(sub_order) + 1
        net_edges: list[tuple[int, int, Fraction | None]] = []
        d_req = Fraction(0)
        for nid in sub_order:
            nd = self.nodes[nid]
            net = nd.u_direct - (nd.c_rent + lf) * nd.h_bits
            if net > 0:
                net_edges.append((src, idx[nid], net))
            elif net < 0:
                net_edges.append((idx[nid], snk, -net))
                d_req += -net
            for p in self.parents[nid]:
                if p in ideal:
                    net_edges.append((idx[nid], idx[p], None))
        max_f, flow_mat, reach = _edmonds_karp_fraction(snk + 1, net_edges, src, snk)
        feasible = max_f == d_req

        edge_flows: dict[tuple[str, str], Fraction] = {}
        attributed = {nid: self.nodes[nid].u_direct for nid in sub_order}
        for nid in sub_order:
            u = idx[nid]
            for p in self.parents[nid]:
                if p in ideal:
                    f_val = flow_mat[u].get(idx[p], Fraction(0))
                    if f_val > 0:
                        edge_flows[(nid, p)] = f_val
                        attributed[nid] -= f_val
                        attributed[p] += f_val

        parasitic_cone = {nid for nid in sub_order if idx[nid] not in reach} if not feasible else set()
        return {
            "feasible": feasible,
            "attributed_u": attributed,
            "edge_flows": edge_flows,
            "total_direct_u": sum((self.nodes[v].u_direct for v in sub_order), Fraction(0)),
            "total_attributed_u": sum(attributed.values(), Fraction(0)),
            "hall_deficit": d_req - max_f,
            "parasitic_cone": parasitic_cone,
        }

    def evaluate_dag_edit(
        self,
        incumbent: set[str],
        action: str,  # "CO_GROW" | "CASCADE_EVICT"
        target_ids: Sequence[str] | set[str],
        b_core: int | float | Fraction,
        lam: int | float | Fraction = 0,
    ) -> dict:
        """Dependency-Closed Atomic Ancestor Co-Grow / Cascade Descendant Eviction (C46 Thm 2)."""
        lf = _F(lam)
        cap = _F(b_core)
        if action == "CO_GROW":
            delta = self.ancestors(target_ids) - incumbent
            nxt = incumbent | delta
            if self.width(nxt) > cap:
                return {"accepted": False, "status": "CAPACITY_BLOCKED", "next_ideal": incumbent, "delta_nodes": delta}
            gain = sum((self.nodes[v].u_direct - (self.nodes[v].c_rent + lf + self.nodes[v].a_write) * self.nodes[v].h_bits for v in delta), Fraction(0))
            ok = bool(delta) and gain > 0
            return {
                "accepted": ok,
                "status": "ACCEPT" if ok else "REJECT",
                "next_ideal": nxt if ok else incumbent,
                "delta_nodes": delta,
                "net_surplus": gain,
            }
        if action == "CASCADE_EVICT":
            delta = self.descendants(target_ids) & incumbent
            nxt = incumbent - delta
            # Saving from evicting entire descendant cone minus reversible eviction damping
            saving = sum(((self.nodes[v].c_rent + lf - self.nodes[v].b_evict) * self.nodes[v].h_bits - self.nodes[v].u_direct for v in delta), Fraction(0))
            ok = bool(delta) and saving > 0
            return {
                "accepted": ok,
                "status": "ACCEPT" if ok else "HOLD_HYSTERESIS",
                "next_ideal": nxt if ok else incumbent,
                "delta_nodes": delta,
                "net_saving": saving,
            }
        raise ValueError(f"Unknown DAG edit action: {action}")

    def allocate_with_cap(self, b_core: int | float | Fraction, exact_small_n: int = 16) -> dict:
        """Wall W2 3-Stage Engineering Solver: Parametric Min-Cut + Bounded CoFundEscrow + Small-K B&B."""
        cap = _F(b_core)
        # Stage 1: Highest-value feasible parametric min-cut closure
        best_ideal: set[str] = set()
        best_val = Fraction(0)
        bps = self.compute_parametric_breakpoints()
        cand_ideals = [set()] + [ideal for _, ideal, _ in bps]
        s0, _ = self.solve_picard_closure(Fraction(0))
        cand_ideals.append(s0)
        for idl in cand_ideals:
            if self.width(idl) <= cap:
                v = self.net_value(idl, 0)
                if v > best_val:
                    best_val, best_ideal = v, set(idl)

        # Stage 2: Bounded CoFundEscrow greedy residual packing on remaining slack
        cur = set(best_ideal)
        while True:
            best_add: tuple[Fraction, set[str]] | None = None
            for nid in self.order:
                if nid in cur:
                    continue
                delta = self.ancestors([nid]) - cur
                if self.width(cur | delta) <= cap:
                    gain = self.net_value(delta, 0)
                    if gain > 0:
                        dens = gain / self.width(delta)
                        if best_add is None or dens > best_add[0]:
                            best_add = (dens, delta)
            if best_add is None:
                break
            cur |= best_add[1]
        if self.net_value(cur, 0) > best_val:
            best_ideal = cur
            best_val = self.net_value(cur, 0)

        # Stage 3: Exact Small-K Branch-and-Bound for |V| <= exact_small_n
        method = "parametric_mincut_plus_cofund"
        if len(self.order) <= exact_small_n:
            method = "exact_small_k_bnb"
            n = len(self.topo_order)
            # Depth-first exact search over valid ideals (topological order guarantees parents precede children)
            def _dfs(i: int, chosen: set[str], used_w: Fraction, cur_v: Fraction) -> None:
                nonlocal best_val, best_ideal
                if cur_v > best_val:
                    best_val = cur_v
                    best_ideal = set(chosen)
                if i == n:
                    return
                # Optimistic upper bound from remaining positive-utility nodes
                rem_pos = sum(
                    (max(Fraction(0), self.nodes[self.topo_order[j]].u_direct - self.nodes[self.topo_order[j]].c_rent * self.nodes[self.topo_order[j]].h_bits) for j in range(i, n)),
                    Fraction(0),
                )
                if cur_v + rem_pos <= best_val:
                    return
                nid = self.topo_order[i]
                nd = self.nodes[nid]
                if self.parents[nid] <= chosen and used_w + nd.h_bits <= cap:
                    chosen.add(nid)
                    _dfs(i + 1, chosen, used_w + nd.h_bits, cur_v + nd.u_direct - nd.c_rent * nd.h_bits)
                    chosen.remove(nid)
                _dfs(i + 1, chosen, used_w, cur_v)

            _dfs(0, set(), Fraction(0), Fraction(0))

        return {
            "method": method,
            "ideal": best_ideal,
            "width": self.width(best_ideal),
            "net_value": best_val,
            "breakpoints": bps,
        }


__all__ = [
    "DAGOrganNode",
    "EditDecision",
    "LedgerPrices",
    "ModuleCandidate",
    "OrganDAGLedger",
    "UnifiedLyapunovLedger",
]
