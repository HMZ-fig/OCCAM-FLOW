"""Regression tests for the released controller, including actual inverse replay."""

import ast
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path
import unittest

from l1 import Config, In, TICKS, UNIT, coarsen, log_lo
from l2a import Audit, Wealth, threshold
from l2b import Graph, Law, Row, Spec, history_key, kt16
from l3 import can_beat_static
from run_v60 import World, fixture_tape, run
from v60 import Lane


class IntegerTests(unittest.TestCase):
    def test_core_operations(self):
        for name in ("l1", "l2a", "l2b", "l3", "v60"):
            code = Path(__file__).with_name(name + ".py").read_text(encoding="utf8")
            for node in ast.walk(ast.parse(code)):
                self.assertNotIsInstance(node, ast.Div)
                if isinstance(node, ast.Constant):
                    self.assertNotIsInstance(node.value, float)
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(node.module, ("random", "run_v60", "time"))

    def test_directed_rounding(self):
        self.assertEqual(coarsen(-13, 19, 5, 2), (-4, 5, 3))
        for a, b in product(range(1, 17), repeat=2):
            lo, hi = log_lo(a, b), -log_lo(b, a)
            x, y = a**TICKS, b**TICKS
            self.assertLessEqual(y << max(0, lo), x << max(0, -lo))
            self.assertLessEqual(x << max(0, -hi), y << max(0, hi))
        self.assertEqual(kt16(0, 0), 8)
        self.assertEqual(kt16(0, 128), 1)
        self.assertEqual(kt16(128, 128), 15)

    def test_contract_trace(self):
        for misses, expected, net in (
            (0, 1118674005264815631232, 13760),
            (2, 167415466418143115346, 776),
        ):
            test = Audit(16 * UNIT, 6 * TICKS, bound_bits=1)
            for i in range(16):
                test.observe(256, 1, 8, 12, 0, int(i >= misses))
            self.assertEqual((test.prediction.lo, test.net), (expected, net))
            self.assertIn("static", test.verdict(16))  # prediction alone cannot bind
        with self.assertRaises(ValueError):
            Audit(UNIT, 0, bound_bits=1).observe(256, 0, 8, 15, 0, 1)
        zero = Wealth(0, 0)
        zero.bet(1, 1, 256)
        self.assertEqual(zero.lo, 0)

    def test_risk_and_power(self):
        for geometric in (True, False):
            spend = sum(Fraction(8 * UNIT, threshold(i, geometric)) for i in range(1, 100))
            self.assertLessEqual(spend, Fraction(1, 16))
        # With 128 perfect trials the tolerance witness cannot reach 2^(7+19).
        self.assertLess(UNIT * 9**128, threshold(19, True) * 8**128)
        self.assertGreater(UNIT * 9**128, threshold(19) * 8**128)

    def test_capacity(self):
        cfg = Config()
        exact = sum(cfg.layout().values())
        self.assertEqual(replace(cfg, core_bits=exact).core_bits, exact)
        with self.assertRaises(ValueError):
            replace(cfg, core_bits=exact - 1)
        with self.assertRaises(ValueError):
            Lane(cfg, 1 << (3 * cfg.steps))
        with self.assertRaises(ValueError):
            Wealth().bet(1, 1, 64)


class FlowTests(unittest.TestCase):
    def test_local_delay_matches_causal_screen(self):
        spec = Spec(True, True, ((1, 1), (3, 2)))
        law = Law(spec, tuple(1 + i % 15 for i in range(16)))
        graph = Graph(law)
        history = []
        for word in (7, 6, 3, 1, 0, 2, None, 1, 0, 4, 0):
            history.append(Row(word, 0, 0, 8))
            graph.observe(word)
            self.assertEqual(graph.forecast(), law.pair(history_key(history, len(history), spec)))
            self.assertEqual(Graph.warm(law, history), graph)
        self.assertEqual(graph.size, 3)
        self.assertFalse(can_beat_static(Law(Spec(True, False, ()), (1, 15))))

    def test_protocol_failures(self):
        lane = Lane(Config(steps=2), 0)
        before = deepcopy(lane)
        for packet in (In(2, 0), In(1, -1), In(1, 32), In(1, 0, 1)):
            with self.assertRaises(ValueError):
                lane.tick(packet)
            self.assertEqual(before, lane)
        self.assertEqual(lane.tick(In(1, 16))["missing"], 1)
        with self.assertRaises(ValueError):
            lane.tick(In(1, 16))
        lane.tick(In(2, 0))
        self.assertIsNone(lane.out)
        self.assertEqual(lane.model.settled, 2)
        with self.assertRaises(ValueError):
            lane.tick(In(3, 0))

    def test_actual_inverse(self):
        # All 2-bit sensor words, including both erasure encodings.
        cfg = Config(steps=2, lines=1)
        for tape, first, second in product(range(64), range(4), range(4)):
            lane = Lane(cfg, tape)
            lane.tick(In(1, first))
            old = deepcopy(lane)
            lane.tick(In(2, second))
            self.assertEqual(lane.inverse(), (old, In(2, second)))

    def test_growth_and_rollback(self):
        cfg = Config(steps=520)
        lane = Lane(cfg, fixture_tape(cfg, 42))
        world = World(cfg, "joint", 42)
        self.assertEqual(lane.model.live.size, 1)
        for t in range(1, 392):
            check = t in (256, 384, 385, 388, 391)
            if check:
                before = deepcopy(lane)
            packet = world.step(lane.out)
            if t == 391:
                packet = In(t, (1 << cfg.lines) ^ lane.out.mask)
            info = lane.tick(packet)
            if check:
                self.assertEqual(lane.inverse(), (before, packet))
            self.assertEqual(info["nodes"], 3 if 388 <= t < 391 else 1)
        self.assertEqual(info["events"], ["withdraw:missing"])
        self.assertFalse(lane.model.active)
        self.assertEqual(lane.model.settled, 391)
        self.assertEqual(len(lane.model.dormant), 1)

    def test_controls(self):
        cfg = Config(steps=520)
        for scene in ("noise", "echo"):
            self.assertEqual(run(cfg, scene, 42)["active"], 0)
        self.assertEqual(run(replace(cfg, degree=1), "joint", 42)["active"], 0)
        self.assertEqual(run(replace(cfg, screen_rows=0), "joint", 42)["work"], 0)
        self.assertEqual(run(replace(cfg, edits=False), "joint", 42)["nodes"], 1)

    def test_rebind_needs_new_evidence(self):
        result = run(Config(steps=3072), "return", 42)
        events = result["events"]
        self.assertEqual(sum("active" in x for x in events), 3)
        t = next(x[0] for x in events if "rebind" in x)
        self.assertIn([t + 128, "handoff"], events)
        self.assertIn([t + 132, "active"], events)


if __name__ == "__main__":
    unittest.main(verbosity=2)
