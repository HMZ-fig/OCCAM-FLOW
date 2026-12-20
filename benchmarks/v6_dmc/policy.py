"""A single action port. Fitting and auditing use disjoint episodes."""

from random import Random

import numpy as np

from macro import UNIT, search
from reader import Q, Reader, command, feedback, fit_dynamics

EPISODE = 250
FIT = 24
AUDIT = 8


def episode(lane, prefix, reader=None, gain=None):
    """The policy sees RGB and its command history only. Port grades remain outside."""
    k = lane.delay
    frame = lane.start()
    z, u = [], []
    for i in range(EPISODE // lane.stride):
        if i < len(prefix):
            action = prefix[i]
        elif gain is None:
            action = 0
        else:
            z.append(reader(frame)[0])
            action = 0 if i < len(prefix) + k else command(gain, z, u, k)
        u.append(action)
        frame = lane.step(action)
    return lane.finish()


def calibrate(lane, prefixes, seed, partial):
    """Collect signed trials with independent excitation. No paired reset."""
    rng = Random(seed + 3000)
    k = lane.delay
    length = 38 // lane.stride
    frames, commands, grades = [], [], []
    for i in range(FIT):
        p = prefixes[(i // 2) % len(prefixes)]
        sign = 1 if i % 2 else -1
        acts = (
            p
            + (0,) * (5 // lane.stride)
            + tuple(
                rng.randint(-UNIT, UNIT)
                for _ in range(length - 6 // lane.stride - 5 // lane.stride)
            )
        )
        acts = [sign * a for a in acts]
        lane.start()
        raw = [lane.step(a) for a in acts]
        report = lane.finish()
        frames.append(raw[-length:])
        commands.append(acts[-length:])
        grades.append(report[len(acts) - length : len(acts)])
    reader = Reader()
    z, valid = reader.fit(np.array(frames), np.array(grades), partial)
    a, b = fit_dynamics(z, np.array(commands), valid, k)
    return reader, a, b


def check_channel(lane, p, reader, a, b, gain, seed):
    """Use a frozen predictor to decode fair signed probes from the second signal."""
    from l1 import TICKS, UNIT as START, log_lo
    from l2a import Wealth

    rng = Random(seed + 40000)
    witness = Wealth()
    hits, misses, costs = [], 0, [0, 0]
    k = lane.delay
    amplitude = 24 if lane.stride == 1 else 16
    for _ in range(AUDIT):
        lane.start()
        u, z = list(p) + [0] * k, []
        for act in u:
            frame = lane.step(act)
            z.append(reader(frame)[0])
        for tick in range(80 // lane.stride, 231 // lane.stride + 1, 30 // lane.stride):
            while len(u) < tick:
                act = command(gain, z, u, k)
                u.append(act)
                z.append(reader(lane.step(act))[0])
            state = np.r_[z[-1], z[-1] - z[-1 - k], u[-k:]]
            forecast = int(a[1] @ state)
            shift = amplitude * int(b[1])
            sign = 2 * rng.getrandbits(1) - 1
            for _ in range(k):
                u.append(sign * amplitude)
                value, n = reader(lane.step(u[-1]))
                z.append(value)
            valid = n == len(reader.ids)
            residual = int(z[-1][1]) * Q - forecast
            costs[0] += (residual - sign * shift) ** 2
            costs[1] += (residual + sign * shift) ** 2
            hit = int(valid and sign * shift * residual > 0)
            misses += int(not valid)
            hits.append(hit)
            witness.bet(2 * hit - 1, 1, 160)
        lane.finish()
    return dict(
        hits=sum(hits),
        probes=len(hits),
        missing=misses,
        paired_sse=costs,
        trace=hits,
        lower_ticks=log_lo(witness.lo, START),
        ticks_per_bit=TICKS,
        pass_channel=witness.lo >= START * 256,
    )


def resample(prefix, stride):
    return tuple(
        sum(prefix[i : i + stride]) // stride for i in range(0, len(prefix), stride)
    )


def train(lane, seed, partial=False):
    lane.phase("propose")

    def grade(prefix):
        lane.start()
        for x in resample(prefix, lane.stride):
            lane.step(x)
        scores = lane.finish()
        return [scores[i // lane.stride] for i in range(len(prefix))]

    prefixes, count = search(grade, seed)
    prefixes = [resample(p, lane.stride) for p in prefixes]
    assert count == 56
    lane.phase("fit")
    reader, a, b = calibrate(lane, prefixes, seed, partial)
    gain = feedback(a, b, 128 * lane.stride**2)
    lane.phase("selection")
    scores = [[] for _ in prefixes]
    for i in range(12):
        if i < 8:
            j = i
        elif i == 8:
            shortlist = sorted(range(8), key=lambda k: scores[k][0], reverse=True)[:2]
            j = shortlist[0]
        else:
            j = shortlist[i % 2]
        score = sum(episode(lane, prefixes[j], reader, gain))
        scores[j].append(score)
    idx = max(shortlist, key=lambda k: sum(scores[k]))
    chosen = prefixes[idx]
    lane.phase("audit")
    audit = check_channel(lane, chosen, reader, a, b, gain, seed)
    if not audit["pass_channel"]:
        gain = None
    facts = dict(
        audit=audit,
        selection=scores,
        chosen=idx,
        prefix=chosen,
        gain=None if gain is None else gain.tolist(),
        signals=len(reader.ids),
        dynamics=[a.tolist(), b.tolist()],
    )
    return (chosen, reader, gain), facts
