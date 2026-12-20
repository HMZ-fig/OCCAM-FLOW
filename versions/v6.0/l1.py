"""OCCAM-FLOW 6.0. Bounded integer arithmetic and port records."""

from bisect import bisect_right
from dataclasses import dataclass
from math import isqrt


TICKS = 1 << 12
UNIT = 1 << 64
F = 1 << 48
RAMP = 4
DRAW_BITS = 3  # one message and two separate bits for the handoff


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def ceildiv(n, d):
    require(d > 0, "positive denominator required")
    return -((-n) // d)


def coarsen(lo, hi, scale, shift):
    require(lo <= hi and shift >= 0, "invalid interval")
    return lo >> shift, ceildiv(hi, 1 << shift), scale - shift


def _upper_powers():
    root = 2 * F
    for _ in range(12):
        root = isqrt(root * F - 1) + 1
    table = [F]
    for _ in range(1, TICKS):
        table.append(ceildiv(table[-1] * root, F))
    return tuple(table)


UP = _upper_powers()


def log_lo(a, b):
    """Lower bound on 4096 log2(a/b), including ratios below one."""
    require(min(a, b) > 0, "nonpositive likelihood")
    k = a.bit_length() - b.bit_length()
    if (a << max(0, -k)) < (b << max(0, k)):
        k -= 1
    v = ((a * F) << max(0, -k)) // (b << max(0, k))
    return k * TICKS + bisect_right(UP, v) - 1


# All binary forecasts use denominator 16. Build the ratio table once.
LOG = tuple(tuple(log_lo(i, j) if i and j else 0 for j in range(16)) for i in range(16))


@dataclass(frozen=True)
class Config:
    steps: int = 1536
    epoch: int = 128
    lines: int = 4  # one assigned service bit, remaining bits available to proposals
    delay: int = 3
    degree: int = 2
    core_bits: int = 1 << 20
    screen_rows: int = 200_000
    probe_blocks: int = 4
    edits: bool = True
    recall: bool = True
    geometric_risk: bool = False

    def __post_init__(self):
        flags = ("edits", "recall", "geometric_risk")
        require(
            all(type(v) is (bool if k in flags else int) for k, v in vars(self).items()),
            "integer configuration only",
        )
        require(1 <= self.lines <= 16 and 1 <= self.delay <= 16, "port or queue width")
        require(0 <= self.degree <= 2 and 16 <= self.epoch <= 256, "search or trial width")
        require(2 <= self.steps <= 16384 and self.delay < self.epoch, "clock or lag")
        require(1 <= self.probe_blocks <= 256 and 0 <= self.screen_rows < 1 << 31, "work limit")
        require(sum(self.layout().values()) <= self.core_bits < 1 << 32, "core capacity")

    @property
    def width(self):
        return self.lines + 1  # includes the physical erasure flag

    @property
    def word_bits(self):
        # e <= 2 over at most one epoch. Covers thresholds and 16-bit products.
        return 128 + max(self.epoch, ceildiv(self.steps, self.epoch) + 10)

    def layout(self):
        """Logical field reservations, including the peak of draft and recovery."""
        span = 2 * self.epoch + self.delay + 1
        return {
            "tables": TICKS * 49 + 16 * 16 * 32,
            "private_tape": DRAW_BITS * self.steps,
            "recovery": (self.width + 2) * self.steps + (self.steps + 1).bit_length(),
            "ring": span * (2 * self.width + 16),
            "live_draft_dormant": 4 * (256 + 2 * (self.delay + 1) * 2),
            "audit_and_products": 24 * self.word_bits,
            "clock_config_and_pending": 8192,
            # Serial search, bounded count arrays and reduction work, no candidate batch.
            "scratch": 2 * span * 128 + 8192,
        }


@dataclass(frozen=True)
class Out:
    trial: int
    mask: int
    action: int
    dump: int = 0


@dataclass(frozen=True)
class In:
    trial: int
    raw: int
    action_return: int = 0
    dump_return: int = 0


def decode(cfg, outbound, reply):
    require(reply.trial == outbound.trial, "unexpected or duplicate trial")
    require(all(type(v) is int for v in vars(reply).values()), "noninteger input")
    require(reply.action_return == reply.dump_return == 0, "clean window exhausted")
    require(0 <= reply.raw < 1 << cfg.width, "port overflow")
    word = reply.raw ^ outbound.mask
    return None if word >> cfg.lines else word
