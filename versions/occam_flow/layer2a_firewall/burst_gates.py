"""BURST.md Layer-2 / OrganBank Gates (Zero-Future-Sample Compression, Age, Dyadic Phase).

Implements exact finite-combinatorial safety gates from Codex BURST.md (f546c757)
with zero modifications to frozen Layer 1 (axiom_core.py) or Layer 2 (referee_probe.py):
  1. TwoSidedCompressionLossGate: exact zero-future-sample worst comparison loss
     max_Y [D(X, Y) - D_T(X, Y)] = max_{U upward} #{i : X_i in B_T(U)},
     plus single-sided conservative replacement sup_Y [D(X, Y) - D(L, Y)] = D(X, L).
  2. ContinuationAgeGate: zero-distribution-prior age retention/discharge gate
     and exact live state count N(n) = n + 1 + floor(n^2 / 4) (N(126) = 4,096 = 12 bits).
  3. DyadicPhaseRefiner: strictly dyadic occupancy-bin refinement B in {1,2,4,8,16,32,64}
     preserving onset/phase timing and guaranteeing monotone forced-saves evidence.
"""
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple


ALLOWED_DYADIC_BINS = (1, 2, 4, 8, 16, 32, 64)


def _leq_vec(a: Sequence[int], b: Sequence[int]) -> bool:
    return all(x <= y for x, y in zip(a, b))


def hall_deficit(
    X: Sequence,
    Y: Sequence,
    leq_fn: Callable = _leq_vec,
) -> int:
    """Exact pairing-blind minimum forced saves D(X, Y) = |X| - max_matching(X <= Y)."""
    n_x = len(X)
    n_y = len(Y)
    adj = [
        [j for j in range(n_y) if leq_fn(X[i], Y[j])]
        for i in range(n_x)
    ]
    match_y = [-1] * n_y

    def _dfs(u: int, seen: list) -> bool:
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                if match_y[v] == -1 or _dfs(match_y[v], seen):
                    match_y[v] = u
                    return True
        return False

    matched = 0
    for u in range(n_x):
        if _dfs(u, [False] * n_y):
            matched += 1
    return n_x - matched


class TwoSidedCompressionLossGate:
    """Exact zero-future-sample pre-freeze compression audit from BURST.md.

    Given a finite poset (P, <=), an order-preserving compression map T: P -> Q,
    and reference records X in P^n:
      - Two-sided worst future comparison loss (ZERO future samples Y required):
            max_Y [D(X, Y) - D_T(X, Y)] = max_{U upward in P} #{i : X_i in B_T(U)}
        where B_T(U) = {x in U : exists y not in U with T(x) <= T(y)}.
      - Single-sided conservative replacement loss:
            sup_Y [D(X, Y) - D(L, Y)] = D(X, L).
    """

    def __init__(self, max_allowed_loss: int = 0):
        if int(max_allowed_loss) < 0:
            raise ValueError("max_allowed_loss must be non-negative")
        self.max_allowed_loss = int(max_allowed_loss)

    @staticmethod
    def verify_order_preserving(
        poset_elems: Sequence,
        T_fn: Callable,
        leq_p: Callable = _leq_vec,
        leq_q: Callable = _leq_vec,
    ) -> bool:
        t_vals = [T_fn(x) for x in poset_elems]
        m = len(poset_elems)
        for i in range(m):
            for j in range(m):
                if leq_p(poset_elems[i], poset_elems[j]):
                    if not leq_q(t_vals[i], t_vals[j]):
                        return False
        return True

    @staticmethod
    def enumerate_upsets(poset_elems: Sequence, leq_p: Callable = _leq_vec) -> List[int]:
        """Return bitmasks of all upward-closed subsets U of finite poset P."""
        m = len(poset_elems)
        up_closure = [0] * m
        for i in range(m):
            mask = 0
            for j in range(m):
                if leq_p(poset_elems[i], poset_elems[j]):
                    mask |= (1 << j)
            up_closure[i] = mask
        upsets = {0}
        frontier = [0]
        while frontier:
            cur = frontier.pop()
            for i in range(m):
                if not (cur & (1 << i)):
                    nxt = cur | up_closure[i]
                    if nxt not in upsets:
                        upsets.add(nxt)
                        frontier.append(nxt)
        return sorted(upsets)

    @classmethod
    def exact_worst_two_sided_loss(
        cls,
        X_records: Sequence,
        poset_elems: Sequence,
        T_fn: Callable,
        leq_p: Callable = _leq_vec,
        leq_q: Callable = _leq_vec,
    ) -> dict:
        """Compute exact max_{U upward} #{i : X_i in B_T(U)} and constructive worst Y*."""
        elems = list(poset_elems)
        elem_to_idx = {e: idx for idx, e in enumerate(elems)}
        m = len(elems)
        if not cls.verify_order_preserving(elems, T_fn, leq_p, leq_q):
            raise ValueError("Compression map T must be order-preserving on poset P")
        t_vals = [T_fn(e) for e in elems]
        # Precompute for each x_idx the bitmask of y_idx with T(x) <= T(y)
        t_dom = [0] * m
        for i in range(m):
            mask = 0
            for j in range(m):
                if leq_q(t_vals[i], t_vals[j]):
                    mask |= (1 << j)
            t_dom[i] = mask

        x_counts = [0] * m
        for rec in X_records:
            if rec not in elem_to_idx:
                raise ValueError(f"Record {rec} not in poset_elems")
            x_counts[elem_to_idx[rec]] += 1

        all_mask = (1 << m) - 1
        upsets = cls.enumerate_upsets(elems, leq_p)
        best_loss = -1
        best_u_mask = 0
        best_b_mask = 0
        for u_mask in upsets:
            not_u = all_mask ^ u_mask
            b_mask = 0
            loss = 0
            for i in range(m):
                if (u_mask & (1 << i)) and (t_dom[i] & not_u):
                    b_mask |= (1 << i)
                    loss += x_counts[i]
            if loss > best_loss:
                best_loss = loss
                best_u_mask = u_mask
                best_b_mask = b_mask

        # Construct exact adversarial future witness Y* achieving D(X, Y*) - D_T(X, Y*) == best_loss
        not_best_u = all_mask ^ best_u_mask
        witness_Y = []
        for rec in X_records:
            xi = elem_to_idx[rec]
            if best_b_mask & (1 << xi):
                cand_mask = t_dom[xi] & not_best_u
                yj = (cand_mask & -cand_mask).bit_length() - 1
                witness_Y.append(elems[yj])
            else:
                witness_Y.append(rec)

        return {
            "worst_loss": int(best_loss),
            "best_upset_indices": [i for i in range(m) if best_u_mask & (1 << i)],
            "boundary_indices": [i for i in range(m) if best_b_mask & (1 << i)],
            "witness_Y": tuple(witness_Y),
            "n_upsets_checked": len(upsets),
        }

    @staticmethod
    def exact_single_sided_replacement_loss(
        X_records: Sequence, L_records: Sequence, leq_p: Callable = _leq_vec
    ) -> int:
        """Exact single-sided conservative replacement bound: sup_Y [D(X,Y) - D(L,Y)] = D(X,L)."""
        return int(hall_deficit(X_records, L_records, leq_fn=leq_p))

    def audit_compression(
        self,
        X_records: Sequence,
        poset_elems: Sequence,
        T_fn: Callable,
        leq_p: Callable = _leq_vec,
        leq_q: Callable = _leq_vec,
        max_loss_override: Optional[int] = None,
    ) -> dict:
        """Pre-freeze OrganBank gate: admit compression T iff exact worst loss <= budget."""
        budget = self.max_allowed_loss if max_loss_override is None else int(max_loss_override)
        res = self.exact_worst_two_sided_loss(X_records, poset_elems, T_fn, leq_p, leq_q)
        admitted = res["worst_loss"] <= budget
        res["budget"] = int(budget)
        res["admitted"] = bool(admitted)
        res["reason"] = "ok" if admitted else "burst_compression_loss_exceeded"
        return res


class ContinuationAgeGate:
    """BURST.md zero-distribution-prior continuation-age retention & discharge gate.

    Retains age a_i at slot i iff there exists a future checkpoint k in J with
        1 <= k - i <= r   and   a_i + (k - i) < b_k;
    immediately discharges (returns None) otherwise.
    Exact live class count over horizon n: N(n) = n + 1 + floor(n^2 / 4).
    At n = 126: N(126) = 126 + 1 + 3969 = 4,096 = 2^12 (exact 12-bit state).
    """

    @staticmethod
    def should_retain(
        i: int,
        a_i: Optional[int],
        J: Iterable[int],
        b_map: Dict[int, int],
        r: int,
    ) -> bool:
        if a_i is None or a_i < 0 or r <= 0:
            return False
        for k in J:
            d = int(k) - int(i)
            if 1 <= d <= int(r):
                bk = b_map.get(int(k))
                if bk is not None and (int(a_i) + d) < int(bk):
                    return True
        return False

    @classmethod
    def update_age(
        cls,
        i: int,
        prev_age: Optional[int],
        event_hit: bool,
        J: Iterable[int],
        b_map: Dict[int, int],
        r: int,
    ) -> Optional[int]:
        if event_hit:
            cand = 0
        elif prev_age is None:
            return None
        else:
            cand = int(prev_age) + 1
        return cand if cls.should_retain(i, cand, J, b_map, r) else None

    @staticmethod
    def formula_live_classes(n: int) -> int:
        n_i = int(n)
        if n_i < 0:
            raise ValueError("n must be non-negative")
        return n_i + 1 + (n_i * n_i) // 4

    @classmethod
    def enumerate_live_classes(cls, n: int) -> dict:
        """Exhaustively enumerate retained (i, age) + discharged classes via should_retain."""
        n_i = int(n)
        live_classes = []
        for i in range(n_i + 1):
            r = n_i - i
            J_i = range(i + 1, n_i + 1)
            # Tightest horizon budget b_k = (n - i) + 2 retains 1 <= a <= min(i, n - i)
            b_map = {k: r + 2 for k in J_i}
            # Discharged state at step i
            live_classes.append((i, None))
            for a in range(1, i + 1):
                if cls.should_retain(i, a, J_i, b_map, r):
                    live_classes.append((i, a))
        formula = cls.formula_live_classes(n_i)
        count = len(live_classes)
        bits_exact = (count - 1).bit_length() if count > 1 else 1
        return {
            "n": n_i,
            "enumerated_count": count,
            "formula_count": formula,
            "exact_match": (count == formula),
            "bit_width": bits_exact,
        }


class DyadicPhaseRefiner:
    """Strictly dyadic occupancy-bin refiner B in {1, 2, 4, 8, 16, 32, 64}.

    Prevents onset/phase timing collapse under false universal shift-invariance and
    guarantees monotone non-decreasing forced saves under dyadic refinement.
    """

    ALLOWED_BINS = ALLOWED_DYADIC_BINS

    @classmethod
    def validate_bins(cls, n_bins: int) -> int:
        b = int(n_bins)
        if b not in cls.ALLOWED_BINS:
            raise ValueError(
                f"Non-dyadic bin count {b} rejected; must be in {cls.ALLOWED_BINS}"
            )
        return b

    @staticmethod
    def bin_histogram(
        lags: Sequence[int],
        n_bins: int,
        horizon: int = 64,
        enforce_dyadic: bool = True,
    ) -> Tuple[int, ...]:
        if enforce_dyadic:
            DyadicPhaseRefiner.validate_bins(n_bins)
        b = int(n_bins)
        h = int(horizon)
        hist = [0] * b
        for lag in lags:
            t = int(lag)
            if 0 <= t < h:
                idx = (t * b) // h
                hist[min(b - 1, idx)] += 1
        return tuple(hist)

    @classmethod
    def coarsen_dyadic(cls, fine_hist: Tuple[int, ...], factor: int = 2) -> Tuple[int, ...]:
        """Exact order-preserving dyadic coarsening summing adjacent pairs."""
        n = len(fine_hist)
        f = int(factor)
        if f <= 0 or n % f != 0 or (n not in cls.ALLOWED_BINS) or ((n // f) not in cls.ALLOWED_BINS):
            raise ValueError(f"Invalid dyadic coarsening from {n} by factor {f}")
        return tuple(sum(fine_hist[i : i + f]) for i in range(0, n, f))

    @classmethod
    def evaluate_dyadic_tower(
        cls,
        ref_lags_list: Sequence[Sequence[int]],
        prot_lags_list: Sequence[Sequence[int]],
        bin_levels: Sequence[int] = (1, 2, 4, 8, 16),
        horizon: int = 64,
    ) -> dict:
        levels = [cls.validate_bins(b) for b in bin_levels]
        saves = {}
        seq = []
        for b in levels:
            rh = [cls.bin_histogram(x, b, horizon=horizon, enforce_dyadic=True) for x in ref_lags_list]
            ph = [cls.bin_histogram(y, b, horizon=horizon, enforce_dyadic=True) for y in prot_lags_list]
            d_val = hall_deficit(rh, ph)
            saves[b] = d_val
            seq.append(d_val)
        monotone = all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1))
        return {
            "bin_levels": levels,
            "forced_saves_by_bin": saves,
            "monotone_non_decreasing": monotone,
        }

    @staticmethod
    def shift_invariant_cluster_profile(
        lags: Sequence[int], window: int = 6
    ) -> Tuple[int, int]:
        """Shift-invariant clustering summary (max events in width-w window, total count)."""
        s = sorted(int(t) for t in lags)
        if not s:
            return (0, 0)
        best = 0
        j = 0
        for i in range(len(s)):
            while j < len(s) and s[j] - s[i] < int(window):
                j += 1
            best = max(best, j - i)
        return (best, len(s))
