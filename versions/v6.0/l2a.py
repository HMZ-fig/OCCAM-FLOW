"""Protected one-step witnesses. This module never reads or updates model parameters."""

from dataclasses import dataclass, field

from l1 import LOG, TICKS, UNIT, ceildiv, require


@dataclass
class Wealth:
    lo: int = UNIT
    hi: int = UNIT

    def multiply(self, lo, hi, den, width):
        require(0 <= lo <= hi <= 2 * den and den > 0, "invalid factor interval")
        require(self.hi.bit_length() + hi.bit_length() <= width, "audit width")
        self.lo = self.lo * lo // den
        self.hi = ceildiv(self.hi * hi, den)

    def bet(self, x, scale, width):
        # X = x / scale in [-1,1], E[X | past] <= 0 under the named null.
        require(abs(x) <= scale, "unbounded bet")
        self.multiply(2 * scale + x, 2 * scale + x, 2 * scale, width)


def success(prob, y):
    return prob if y else 16 - prob


def gain(old, new, y):
    if y is None:
        return -4 * TICKS
    return LOG[success(new, y)][success(old, y)]


@dataclass
class Audit:
    """One predeclared draft. No restarts or exclusions inside an epoch."""

    threshold: int
    cost: int
    bound_bits: int = 4
    n: int = 0
    gross: int = 0
    prediction: Wealth = field(default_factory=Wealth)
    contrast: Wealth = field(default_factory=Wealth)
    tolerance: Wealth = field(default_factory=Wealth)
    rivals: tuple = field(default_factory=lambda: tuple(Wealth() for _ in range(4)))

    @property
    def net(self):
        return self.gross - self.cost

    def observe(self, width, u, old, new, orientation, y):
        require(1 <= self.bound_bits <= 4, "invalid log gain bound")
        # The committed bound must cover both outcomes, including the unobserved one.
        for a, b in ((old, new), (16 - old, 16 - new)):
            require(
                0 < min(a, b) and max(a, b) <= min(a, b) << self.bound_bits,
                "forecast outside committed gain bound",
            )
        beta = self.bound_bits * TICKS
        delta = gain(old, new, y) if y is not None else -beta
        self.gross += delta
        self.n += 1
        upper = -gain(new, old, y) if y is not None else delta
        den = 2 * beta
        self.prediction.multiply(den + delta, den + upper, den, width)
        # The table and both assignments were sealed before the fair arm was drawn.
        hit = int(y is not None and y == (u ^ orientation))
        self.contrast.bet(2 * hit - 1, 1, width)  # action-independent reply
        self.tolerance.bet(4 * hit - 3, 4, width)  # conditional hit rate <= 3/4
        for truth_table, rival in enumerate(self.rivals):
            # Every fixed memoryless binary channel has an optimal deterministic rule.
            rival_hit = int(y == ((truth_table >> u) & 1))
            rival.bet(hit - rival_hit if y is not None else -1, 1, width)

    def verdict(self, epoch):
        require(self.n == epoch, "incomplete audit")
        failed = []
        for name, tests in (
            ("prediction", (self.prediction,)),
            ("action", (self.contrast,)),
            ("static", self.rivals),
            ("tolerance", (self.tolerance,)),
        ):
            if any(test.lo < self.threshold for test in tests):
                failed.append(name)
        if self.net <= 0:
            failed.append("price")
        return tuple(failed)


def threshold(epoch_id, geometric=False):
    # Total risk <= 1/16. Eight streams per epoch (seven draft tests + one monitor).
    require(epoch_id >= 1, "invalid epoch")
    inverse_share = 1 << epoch_id if geometric else epoch_id * (epoch_id + 1)
    return (UNIT << 7) * inverse_share


def monitor(wealth, hit, width, boundary):
    # H0 conditional error <= 1/4. Missing takes the lowest factor, not a claimed shift.
    wealth.bet(-1 if hit is None or hit else 3, 4, width)
    if wealth.lo >= boundary:
        return "alarm"
    if wealth.hi >= boundary:
        return "unresolved"
    return ""
