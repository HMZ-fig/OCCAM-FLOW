"""Finite conditional laws. Messages carry one observed bit after a positive delay."""

from dataclasses import dataclass, field
from itertools import combinations

from l1 import require


@dataclass(frozen=True)
class Row:
    word: int | None
    command: int
    mask: int
    forecast: int  # numerator over 16, frozen before receipt


@dataclass(frozen=True, order=True)
class Spec:
    drive: bool
    current: bool
    taps: tuple  # (delay, bit index) pairs

    @property
    def rows(self):
        return 1 << (self.drive + self.current + len(self.taps))


def programs(cfg):
    """Allow joint contexts even if neither component has useful marginal gain."""
    sources = tuple((d, b) for d in range(1, cfg.delay + 1) for b in range(cfg.lines))
    for size in range(cfg.degree + 1):
        for taps in combinations(sources, size):
            for current in (False, True):
                for drive in (False, True):
                    yield Spec(drive, current, taps)


def bit(word, line=0):
    return None if word is None else (word >> line) & 1


def history_key(history, stop, spec):
    """Context for output at stop. Never inspect the target row or its successors."""
    key = 0
    if spec.current:
        if stop == 0 or history[stop - 1].word is None:
            return None
        key = bit(history[stop - 1].word)
    for lag, line in spec.taps:
        i = stop - 1 - lag
        if i < 0 or history[i].word is None:
            return None
        key = 2 * key + bit(history[i].word, line)
    return key


def kt16(ones, n):
    """Half-count estimate rounded once. Both outcomes share exactly 16 units."""
    require(0 <= ones <= n, "invalid count")
    den = 2 * n + 2
    return max(1, min(15, (16 * (2 * ones + 1) + den // 2) // den))


@dataclass(frozen=True)
class Law:
    spec: Spec
    table: tuple

    def __post_init__(self):
        require(
            len(self.table) == self.spec.rows and all(0 < x < 16 for x in self.table),
            "invalid probability table",
        )

    def price(self, cfg, reuse=False):
        index_bits = (cfg.delay * cfg.lines - 1).bit_length()
        # Source flag + bank index, or source + command/current flags, degree, taps, table.
        d = 2 if reuse else 5 + index_bits * len(self.spec.taps) + 4 * len(self.table)
        return d + 2 * (d + 1).bit_length() - 1

    def pair(self, key):
        if key is None:
            return (8, 8)
        if self.spec.drive:
            return self.table[2 * key], self.table[2 * key + 1]
        return (self.table[key],) * 2


ROOT = Law(Spec(False, False, ()), (8,))


def fit(history, first, end, spec):
    counts = [[0, 0] for _ in range(spec.rows)]
    for i in range(first, end):
        row = history[i]
        key = history_key(history, i, spec)
        if row.word is None or key is None:
            continue
        index = 2 * key + row.command if spec.drive else key
        counts[index][0] += bit(row.word)
        counts[index][1] += 1
    return Law(spec, tuple(kt16(ones, n) for ones, n in counts))


@dataclass
class Flow:
    """One read head per admitted source. Values end at the currently observed tick."""

    lag: int
    line: int
    queue: tuple = ()

    def read(self, word):
        self.queue = (*self.queue, bit(word, self.line))[-(self.lag + 1) :]

    def deliver(self):
        return self.queue[0] if len(self.queue) > self.lag else None


@dataclass
class Graph:
    law: Law = ROOT
    current: int | None = None
    children: list = field(default_factory=list, init=False)

    def __post_init__(self):
        self.children = [Flow(*tap) for tap in self.law.spec.taps]

    @property
    def size(self):
        return 1 + len(self.children)

    def observe(self, word):
        self.current = bit(word)
        for child in self.children:
            child.read(word)

    def forecast(self):
        key = self.current if self.law.spec.current else 0
        for child in self.children:
            value = child.deliver()
            if value is None or key is None:
                return (8, 8)
            key = 2 * key + value
        return self.law.pair(key)

    @classmethod
    def warm(cls, law, history):
        graph = cls(law)
        lag = max((c.lag for c in graph.children), default=0)
        for row in history[-(lag + 1) :]:
            graph.observe(row.word)
        return graph


def orientation(pair):
    """Optimal one-step bijection for a fair private message. Ties preserve arm order."""
    return int(pair[0] > pair[1])
