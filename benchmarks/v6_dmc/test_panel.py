"""Focused regression tests. The simulator runs are separately replayable."""

import unittest
from pathlib import Path
import numpy as np

from macro import expand, UNIT
from reader import Reader, Q, feedback, linfit
from policy import resample, episode
from run import legacy


class Tests(unittest.TestCase):
    def test_integer_fit(self):
        x = np.arange(-60, 61)[:, None]
        w = linfit(x, 3 * x)
        self.assertLess(abs(int(w[0, 0]) - 3 * Q), 100)
        a, b = np.eye(2, dtype=np.int64) * Q, np.array([Q, 0])
        self.assertEqual(feedback(a, b, 1, h=1).tolist(), [Q // 2, 0])

    def test_program(self):
        for t in range(1, 60):
            p = expand((t, t + 86, 86))
            self.assertEqual(sum(p), 0)
            self.assertLessEqual(max(map(abs, p)), UNIT)
            self.assertEqual(resample(p, 1), p)
            self.assertEqual(sum(resample(p, 2)), 0)

    def test_port_contract(self):
        for name in ("macro.py", "reader.py", "policy.py"):
            self.assertTrue(
                legacy.audit_zero_physics_leak(Path(__file__).with_name(name))["passed"]
            )

        class Fake:
            delay = 3
            stride = 1

            def __init__(self, grade):
                self.grade = grade
                self.commands = []

            def start(self):
                return np.array([0, 0])

            def step(self, a):
                self.commands.append(a)
                return np.array([len(self.commands), 0])

            def finish(self):
                return self.grade

        runs = [Fake(i) for i in (-10, 1000)]
        for port in runs:
            episode(port, [1, 2], lambda f: (f, 1), np.array([Q, 0, 0, 0, 0, 0, 0]))
        self.assertEqual(runs[0].commands, runs[1].commands)
        self.assertEqual(len(runs[0].commands), 250)
        self.assertEqual(runs[0].commands[:6], [1, 2, 0, 0, 0, -5])

    def test_frozen_reader(self):
        reader = Reader()
        with np.load(
            Path(__file__).parent / "results" / "Clean_0.npz", allow_pickle=False
        ) as saved:
            vars(reader).update(saved)
        before = {name: a.copy() for name, a in vars(reader).items()}
        for c in [0, 255, 93]:
            v, _ = reader(np.full((64, 64, 3), c, dtype=np.uint8))
            self.assertEqual(v.dtype.kind, "i")
        for k, v in vars(reader).items():
            np.testing.assert_array_equal(before[k], v)


if __name__ == "__main__":
    unittest.main()
