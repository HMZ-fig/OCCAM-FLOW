"""Reproducible v6.0 fixtures. No offline training data or reward input."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

from l1 import DRAW_BITS, Config, In, require
from v60 import Lane


SCENES = ("delayed", "joint", "shift", "echo", "noise", "return")
SEEDS = (42, 43, 44, 45, 46)


class World:
    """Finite controlled permutations. Side tapes rotate, never sample during execution."""

    def __init__(self, cfg, scene, seed):
        require(scene in SCENES, "unknown scene")
        require(cfg.lines == 4, "fixtures have four observation lines")
        self.cfg, self.scene = cfg, scene
        self.n = cfg.steps + 4
        rng = Random(seed)
        self.streams = tuple(rng.getrandbits(self.n) for _ in range(4))
        self.source = 1 + rng.randrange(3)
        self.other = (self.source % 3) + 1
        self.y = self.bath = self.blank = self.clock = 0
        # This register reverses the effect partway through the shift run.
        self.flips = 0
        if scene == "shift":
            self.flips = ((1 << cfg.steps) - 1) ^ ((1 << (cfg.steps // 2)) - 1)
        if scene == "return":
            self.flips = ((1 << (cfg.steps // 3)) - 1) << (cfg.steps // 3)

    def _rotate(self, x):
        return (x >> 1) | ((x & 1) << (self.n - 1))

    def step(self, outgoing):
        require(outgoing.trial == self.clock + 1 <= self.cfg.steps, "physical horizon")
        u = outgoing.action
        a = self.streams
        # The high end of a rotated stream contains previously visible bits.
        cause = (a[self.source] >> (self.n - 2)) & 1
        if self.scene == "joint":
            cause ^= (a[self.other] >> (self.n - 1)) & 1
        if self.scene == "echo":
            # Swap with a clean register, then apply the action. Preserve the old bit.
            old = self.y
            self.y = (self.blank & 1) ^ u
            self.blank = self._rotate((self.blank & ~1) | old)
        elif self.scene == "noise":
            self.y ^= a[0] & 1
        else:
            self.y ^= u ^ cause ^ (self.flips & 1)
        self.flips = self._rotate(self.flips)
        self.streams = tuple(self._rotate(x) for x in a)
        word = self.y | sum((self.streams[i] & 1) << i for i in range(1, 4))
        # A = D = 1. The entire bath has exactly 2*steps bits.
        old = self.bath & 3
        self.bath = (self.bath >> 2) | ((2 * u + outgoing.dump) << (2 * self.cfg.steps - 2))
        self.clock += 1
        return In(self.clock, outgoing.mask ^ word, old >> 1, old & 1)


def fixture_tape(cfg, seed):
    return Random(seed + 10_000_019).getrandbits(DRAW_BITS * cfg.steps)


def run(cfg, scene, seed, trace=None):
    world = World(cfg, scene, seed)
    lane = Lane(cfg, fixture_tape(cfg, seed))
    hits = active = active_hits = work = 0
    modes, events = Counter(), []
    while lane.out is not None:
        rec = world.step(lane.out)
        info = lane.tick(rec)
        modes[info["mode"]] += 1
        hits += info["hit"]
        active += info["active"]
        active_hits += info["hit"] * info["active"]
        work += info["work"]
        if info["events"]:
            events.append([info["tick"], *info["events"]])
        if trace:
            trace.write(json.dumps(dict(seed=seed, scene=scene, raw=rec.raw, **info)) + "\n")
    return dict(
        seed=seed,
        scene=scene,
        steps=cfg.steps,
        hits=hits,
        active=active,
        active_hits=active_hits,
        modes=dict(modes),
        work=work,
        nodes=lane.model.live.size,
        taps=lane.model.live.law.spec.taps,
        events=events,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=(*SCENES, "all"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--steps", type=int, default=1536)
    parser.add_argument("--epoch", type=int, default=128)
    parser.add_argument("--core-bits", type=int, default=1 << 20)
    parser.add_argument("--degree", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--no-edits", action="store_true")
    parser.add_argument("--no-recall", action="store_true")
    parser.add_argument("--geometric-risk", action="store_true")
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    cfg = Config(
        steps=args.steps,
        epoch=args.epoch,
        core_bits=args.core_bits,
        degree=args.degree,
        edits=not args.no_edits,
        recall=not args.no_recall,
        geometric_risk=args.geometric_risk,
    )
    scenes = SCENES if args.scene == "all" else (args.scene,)
    print(json.dumps(dict(version="6.0", configuration=vars(cfg), reservation=cfg.layout())))
    trace = args.trace.open("x", encoding="utf8") if args.trace else None
    try:
        for scene in scenes:
            for seed in args.seeds:
                print(json.dumps(run(cfg, scene, seed, trace)), flush=True)
    finally:
        if trace:
            trace.close()


if __name__ == "__main__":
    main()
