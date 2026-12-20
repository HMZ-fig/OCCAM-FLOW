"""Finite search over balanced run lengths. Only the external trial grades are used."""

from random import Random

UNIT = 64
SUB = 16


def expand(parts):
    """Decode alternate signed runs with fractional boundary cells."""
    out = []
    pos = 0
    sign = 1
    for duration in parts:
        for _ in range(duration):
            if pos % SUB == 0:
                out.append(0)
            out[-1] += sign * (UNIT // SUB)
            pos += 1
        sign = -sign
    return tuple(out)


def program(triple):
    i, j, d = triple
    return expand((i, i + j, j + d, d))


def score(program, grades):
    n = len(program)
    cost = n * 4000 - sum(grades[:n])
    dwell = 48000 - sum(grades[n:])
    return -cost - 4 * dwell - max(dwell - 9000, 0) * 4


def search(play, seed, trials=56):
    rng = Random(seed)
    pool = {}

    def attempt(c):
        i, j, d = c
        if c in pool or min(i, j) <= 0 or d < 0 or sum(c) > 22 * SUB:
            return False
        p = program(c)
        pool[c] = score(p, play(p + (0,) * 12))
        return True

    def ranked():
        return sorted(pool, key=pool.get, reverse=True)

    grid = [(i * SUB, j * SUB, 0) for i in range(3, 20, 3) for j in range(3, 22 - i, 3)]
    rng.shuffle(grid)
    for c in grid:
        attempt(c)
    for step in [SUB, SUB // 2, SUB // 4]:
        x, y, d = ranked()[0]
        for i, j in ((0, 1), (0, -1), (-1, 0), (1, 0), (-1, 1), (1, -1)):
            attempt((x + i * step, y + j * step, d))
    for d in [1, 2, 3, 4, 5, 6]:
        x, y, _ = ranked()[0]
        attempt((x, y, d * SUB))
    while len(pool) < trials:
        i, j, d = rng.choice(ranked()[:4])
        s = rng.choice([1, 2, 4, 8])
        attempt(
            (
                i + s * rng.randint(-2, 2),
                j + s * rng.randint(-2, 2),
                d + rng.randrange(-16, 25, 4),
            )
        )
    return [program(p) for p in ranked()[:8]], len(pool)
