"""Finite witnesses for the three-layer contract. Run with python -I -B."""

from collections import Counter
from fractions import Fraction
from itertools import product

BIT = (0, 1)


def boundary(s, mask, u, dump, bath):
    """Controlled permutation followed by XOR and a two-word bath rotation."""
    new = s ^ u
    return new, mask ^ new, *bath[:2], bath[2:] + (u, dump)


def check_port():
    space = set(product(BIT, BIT, BIT, BIT, product(BIT, repeat=4)))
    assert {boundary(*row) for row in space} == space
    for row in space:
        state, raw, a, d, bath = boundary(*row)
        assert (state ^ bath[-2], raw ^ state, *bath[-2:], (a, d) + bath[:2]) == row
    for s, words in product(BIT, product(product(BIT, repeat=3), repeat=2)):
        bath = (0,) * 4
        for mask, u, dump in words:
            s, raw, a, d, bath = boundary(s, mask, u, dump, bath)
            assert (a, d, raw ^ mask) == (0, 0, s)

    # A two-step causal mask has one initial bit and two second-step cases.
    def encode(y, m):
        x = y[0] ^ m[0]
        return x, y[1] ^ m[1 + x]

    for old, new in product(product(BIT, repeat=3), repeat=2):
        for y in product(BIT, repeat=2):
            x, z = encode(y, old)
            replay = encode((x ^ old[0], z ^ old[1 + x]), new)
            assert replay == encode(y, new)
    print("I   256 boundary inputs, 128 clean paths, 256 remasked replays")


def match_slots(rule, k):
    """Independent bipartite matching from clean inputs to physical output slots."""
    choices = [
        [(j, r, u, d) for r in range(k[j]) for d in BIT]
        for i in BIT for _ in range(k[i]) for z in BIT
        for j, u in [rule[2 * i + z]]
    ]
    owner = {}

    def assign(x, visited):
        for slot in choices[x]:
            if slot in visited:
                continue
            visited.add(slot)
            if slot not in owner or assign(owner[slot], visited):
                owner[slot] = x
                return True
        return False

    return all(assign(x, set()) for x in range(len(choices)))


def positive_ratio_exists(rule):
    """Intersect all a + b*(k1/k0) <= 0 over positive rationals."""
    lo, hi = Fraction(0), None
    for j, u in product(BIT, repeat=2):
        a = rule[:2].count((j, u)) - 2 * (j == 0)
        b = rule[2:].count((j, u)) - 2 * (j == 1)
        if b < 0:
            lo = max(lo, Fraction(-a, b))
        elif b > 0:
            cap = Fraction(-a, b)
            hi = cap if hi is None else min(hi, cap)
        elif a > 0:
            return False
    return hi is None or (hi > 0 and hi >= lo)


def check_cut():
    counts = Counter()
    for rule in product(product(BIT, BIT), repeat=4):
        least = None
        for total in range(2, 6):
            for k0 in range(1, total):
                k = (k0, total - k0)
                load = Counter()
                for i, z in product(BIT, BIT):
                    load[rule[2 * i + z]] += k[i]
                fits = all(n <= 2 * k[j] for (j, u), n in load.items())
                assert fits == match_slots(rule, k)
                if fits and least is None:
                    least = total
        assert positive_ratio_exists(rule) == (least is not None)
        counts[least] += 1
    assert counts == {2: 204, 3: 24, None: 28}
    print("II  2,560 matching checks, 256 rules, minimum representatives", dict(counts))

    # State 0 copies the sensor, state 1 always enters 0. The action equals the next label.
    rule = ((0, 0), (1, 1), (0, 0), (0, 0))
    assert not match_slots(rule, (1, 1)) and match_slots(rule, (2, 1))
    labels = [0, 0, 1]
    table, used = {}, Counter()
    for m, z in product(range(3), BIT):
        j, u = rule[2 * labels[m] + z]
        slot = used[j, u]
        used[j, u] += 1
        dest = (0 if j == 0 else 2) + slot // 2
        table[m, z, 0, 0] = dest, 0, u, slot % 2
        assert labels[dest] == j
    full = set(product(range(4), BIT, BIT, BIT))
    table.update(zip(sorted(full - table.keys()), sorted(full - set(table.values()))))
    assert set(table.values()) == full == table.keys()
    print("II  6 reachable updates extended to a 32-state permutation")


def check_edits():
    kraft = Fraction(1, 2)  # stay
    for d in range(256):
        length = 1 + (2 * (d + 1).bit_length() - 1) + d
        kraft += Fraction(1 << d, 1 << length)
        assert length - 1 == d + 2 * (d + 1).bit_length() - 1
    assert kraft < 1
    # Positive rational laws with TV < 1/16 and log loss excess > 3 bits.
    p, q = Fraction(1, 16), Fraction(1, 1 << 64)
    assert p - q < Fraction(1, 16)
    assert (p / q) * ((1 - p) / (1 - q)) ** 15 > 1 << 48  # 2^(16 KL)
    print("III edit codes through 255 payload bits, TV / log-loss counterexample")


def check_integer_decisions():
    """Independent exact enclosure of the 16-step prediction example."""
    unit, scale = 4096, 1 << 64
    assert (1 << 6492) < 3**unit < (1 << 6493)
    paid = admitted = 0
    for bits in product(BIT, repeat=16):
        w, net = scale, -6 * unit
        for hit in bits:
            gain = 2396 if hit else -unit
            net += gain
            w = (w * (2 * unit + gain)) // (2 * unit)
        h = sum(bits)
        assert (net > 0) == (3**h > 1 << 22)
        for endpoint in (2396, 2397):
            v = (2 * unit + endpoint) ** h * unit ** (16 - h)
            assert (w >= 16 * scale) == (v >= 16 * (2 * unit) ** 16)
        paid += net > 0
        admitted += net > 0 and w >= 16 * scale
    assert (paid, admitted) == (137, 17)
    print("III 65,536 ordered paths, 137 positive surpluses, 17 eligible handoffs")


def check_reversible_audit():
    """Six fair assignments. Both frozen codes are prepaid. An edit costs one extra bit."""
    steps, unit, scale = 6, 4096, 1 << 64

    def forward(core, raw):
        seed, prefix, mask, wealth, net, active = core
        i = len(prefix)
        assert i <= steps
        y = raw ^ mask
        if i == steps:
            # A final common command tests the deployed decoder without reopening the audit.
            return seed, prefix + (raw,), y, wealth, net, active
        assert not active
        # Frozen rule for both arms. Actual command is seed[i].
        guesses = (mask, mask ^ 1)
        gain = 2396 if y == guesses[seed[i]] else -unit
        w = wealth * (2 * unit + gain) // (2 * unit)
        eligible = i + 1 == steps and net + gain > 0 and w >= 4 * scale
        return seed, prefix + (raw,), y, w, net + gain, eligible

    def initial(seed):
        return seed, (), 0, scale, -unit, False

    def inverse(core):
        seed, prefix = core[:2]
        old = initial(seed)
        for raw in prefix[:-1]:
            old = forward(old, raw)
        return old, prefix[-1]

    deployed = Counter()
    for seed, noise in product(product(BIT, repeat=steps), repeat=2):
        core, state, bath = initial(seed), 0, (0,) * (2 * (steps + 1))
        for i, action in enumerate(seed + (0,)):
            mask = core[2]
            if i == steps:
                assert core[-1] == (sum(noise) == 0)
                forecast = Fraction(3, 4) if core[-1] else Fraction(1, 2)
                deployed[forecast] += 1
            # Fixed-action world permutation. Rotate the noise register after the XOR.
            state ^= action ^ noise[0]
            noise = noise[1:] + noise[:1]
            raw = state ^ mask
            assert bath[:2] == (0, 0)
            bath = bath[2:] + (action, 0)
            new = forward(core, raw)
            assert new[2] == state and inverse(new) == (core, raw)
            core = new
    assert deployed == {Fraction(3, 4): 64, Fraction(1, 2): 4032}
    print("I-III 4,096 paths, 6 audit trials + 1 post-decision step, 28,672 inverses, 64 edits")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the checks execute.")
    check_port()
    check_cut()
    check_edits()
    check_integer_decisions()
    check_reversible_audit()
