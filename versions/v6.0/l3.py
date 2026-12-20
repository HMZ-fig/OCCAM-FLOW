"""Finite proposal search and lifecycle. No access to the world's state or drawing tape."""

from dataclasses import dataclass

from l1 import RAMP, TICKS, require
from l2a import Audit, gain, threshold
from l2b import Graph, Law, bit, fit, history_key, orientation, programs


@dataclass(frozen=True)
class Proposal:
    law: Law
    cost: int
    score: int
    reuse: bool


def bill(law, cfg, reuse=False):
    # One price for the program and one explicit price for extra line residence.
    return TICKS * (law.price(cfg, reuse) + sum(2 * (d + 1) for d, _ in law.spec.taps))


def can_beat_static(law):
    """If all supported contexts prescribe one bijection, a named rival matches every hit."""
    if not law.spec.drive:
        return False
    return len({orientation(law.pair(i)) for i in range(law.spec.rows // 2)}) > 1


def search(cfg, history, live, dormant):
    """Last N rows screen the preceding N-row fit. Bounded serial enumeration."""
    n = cfg.epoch
    if not cfg.edits or len(history) < n:
        return None, 0
    mid = len(history) - n
    best, used = None, 0

    def consider(law, reuse):
        nonlocal best
        if law == live or not can_beat_static(law):
            return
        cost = bill(law, cfg, reuse)
        score = -cost
        for i in range(mid, len(history)):
            row = history[i]
            key = history_key(history, i, law.spec)
            q = law.pair(key)[row.command]
            score += gain(row.forecast, q, bit(row.word))
        if score > 0 and (best is None or score > best.score):
            best = Proposal(law, cost, score, reuse)

    for prior in dormant:
        if used + n > cfg.screen_rows:
            break
        consider(prior, True)
        used += n
    if mid < n:
        return best, used
    for spec in programs(cfg):
        if used + 2 * n > cfg.screen_rows:
            break
        consider(fit(history, mid - n, mid, spec), False)
        used += 2 * n
    return best, used


@dataclass
class Shadow:
    graph: Graph
    audit: Audit
    reuse: bool

    @classmethod
    def start(cls, proposal, history, epoch_id, geometric):
        return cls(
            Graph.warm(proposal.law, history),
            Audit(threshold(epoch_id, geometric), proposal.cost),
            proposal.reuse,
        )


@dataclass(frozen=True)
class Plan:
    """Everything here is fixed before the private draw."""

    mode: str
    incumbent: tuple
    candidate: tuple | None
    fraction: int  # numerator over RAMP, 0 during a shadow audit
    active: bool

    def options(self):
        return (self.incumbent, self.candidate) if self.fraction else (self.incumbent,)


def plan(incumbent, shadow, handoff, active, quiet):
    if handoff:
        require(shadow is not None and 1 <= handoff <= RAMP, "bad handoff")
        return Plan("GROW", incumbent, shadow.graph.forecast(), handoff, active)
    candidate = shadow.graph.forecast() if shadow else None
    if active:
        mode = "ACT"
    elif quiet and not shadow:
        mode = "SLEEP"
    else:
        mode = "PROBE"
    return Plan(mode, incumbent, candidate, 0, active)
