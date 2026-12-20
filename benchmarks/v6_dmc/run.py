"""Run the integer pixel extension in the unchanged legacy DMControl harness."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np

from macro import UNIT
from policy import EPISODE, episode, train
from reader import Reader

HERE = Path(__file__).resolve().parent
VERSIONS = HERE.parents[1] / "versions"
sys.path[:0] = [str(VERSIONS / "v6.0"), str(VERSIONS / "v5.3")]
import run_v53_harness as legacy  # noqa: E402

MODES = ("Clean", "NoisyTV_SwitchMirror", "RGB84")
AR = 4


class RGB84:
    """Default suite rendering, camera 0. Eight simulator ticks per command."""

    def __init__(self, seed):
        self.base = legacy.suite.load(
            "cartpole", "swingup", task_kwargs={"random": seed}
        )

    def render(self):
        return self.base.physics.render(84, 84, camera_id=0).transpose(2, 0, 1)

    def reset(self):
        self.base.reset()
        return self.render()

    def advance(self, action):
        total = 0.0
        for _ in range(8):
            ts = self.base.step(action)
            total += float(ts.reward or 0.0)
        return total, ts.last()

    def step(self, action):
        total, done = self.advance(action)
        return self.render(), total, done


class Lane:
    """External boundary. Only integer commands cross out and RGB comes back."""

    def __init__(self, seed, mode, training):
        self.stride = 2 if mode == "RGB84" else 1
        self.delay = 2 if self.stride == 2 else 3
        self.env = (
            RGB84(seed)
            if mode == "RGB84"
            else legacy.PixelDMControlEnv(
                "cartpole",
                "swingup",
                seed=seed,
                action_repeat=AR,
                distractor_mode=mode,
                shadow_size=0,
            )
        )
        self.training = training
        self.n = 0
        self.t0 = monotonic()
        self.returns = []
        self.actions = []
        self.initial = []
        self.open = False
        self.marks = {}

    def phase(self, name):
        self.marks[name] = [len(self.returns), round(monotonic() - self.t0, 2)]
        print(name, self.marks[name], flush=True)

    def start(self):
        assert not self.open
        self.open = True
        self.rewards = []
        obs = self.env.reset().transpose(1, 2, 0)
        if not self.training:
            self.initial.append(sha256(obs.tobytes()).hexdigest())
            self.actions.append([])
        return obs

    def step(self, action):
        assert self.open and isinstance(action, int) and abs(action) <= UNIT
        img, r, done = self.env.step([action / UNIT])
        self.rewards.append(r)
        if not self.training:
            self.actions[-1].append(action)
        self.n += 1
        assert bool(done) == (len(self.rewards) == EPISODE // self.stride)
        return img.transpose(1, 2, 0)

    def finish(self):
        assert self.open
        while len(self.rewards) < EPISODE // self.stride:
            if self.stride == 1:
                self.step(0)
            else:
                # The unused suffix is charged. Its images are never requested.
                r, done = self.env.advance([0.0])
                self.rewards.append(r)
                self.n += 1
                assert bool(done) == (len(self.rewards) == EPISODE // self.stride)
        self.returns.append(sum(self.rewards))
        self.open = False
        if self.training:
            return [round(1000 * r / self.stride) for r in self.rewards]


def evaluate(result, reader):
    seed, mode = result["eval_seed"], result["mode"]
    gain = None if result["gain"] is None else np.array(result["gain"], dtype=np.int64)
    scores = {}
    tapes = []
    initial = []
    # Keep each renderer alive until all comparisons finish. Destruction of
    # a previous context during initialization of its successor can unbind it.
    lanes = []
    for arm in ("feedback", "open_loop", "permuted_tape"):
        test = Lane(seed, mode, False)
        lanes.append(test)
        for i in range(10):
            if arm == "permuted_tape":
                episode(test, tapes[i - 1])
            else:
                episode(
                    test, result["prefix"], reader, gain if arm == "feedback" else None
                )
        assert test.n * AR * test.stride == 10000
        if arm == "feedback":
            tapes = test.actions
            initial = test.initial
        assert test.initial == initial, (arm, test.initial, initial)
        scores[arm] = test.returns
        print(seed, mode, arm, np.mean(test.returns), np.std(test.returns), flush=True)
    scores["initial_sha256"] = initial
    return scores


def run(seed, mode, destination, partial=False):
    files = ["macro.py", "reader.py", "policy.py"]
    code = [HERE / f for f in files + ["run.py"]] + [
        VERSIONS / "v5.3" / "run_v53_harness.py",
        VERSIONS / "v6.0" / "l1.py",
        VERSIONS / "v6.0" / "l2a.py",
    ]
    checks = [legacy.audit_zero_physics_leak(HERE / f) for f in files]
    assert all(test["passed"] for test in checks)
    start = monotonic()
    lane = Lane(seed, mode, True)
    (prefix, reader, gain), facts = train(lane, seed, partial)
    lane.phase("frozen")
    assert lane.n * AR * lane.stride == 100000 and len(lane.returns) == 100
    print("channel", facts["audit"], flush=True)
    result = dict(
        seed=seed,
        mode=mode,
        partial=partial,
        task="cartpole/swingup",
        repeat=AR * lane.stride,
        steps=AR * lane.n * lane.stride,
        versions={k: version(k) for k in ["numpy", "dm-control", "mujoco", "torch"]},
        file_sha256={f.name: sha256(f.read_bytes()).hexdigest() for f in code},
        code_checks=checks,
        training=lane.returns,
        phases=lane.marks,
        **facts,
    )
    result["eval_seed"] = seed + 10000
    result["reader_bytes"] = sum(v.nbytes for v in vars(reader).values())
    with destination.with_suffix(".npz").open("xb") as target:
        np.savez_compressed(target, **vars(reader))
    result.update(evaluate(result, reader))
    result["seconds"] = round(monotonic() - start, 2)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--mode", choices=MODES, default="Clean")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    reader_switch = parser.add_mutually_exclusive_group()
    reader_switch.add_argument("--partial", action="store_true")
    reader_switch.add_argument(
        "--robust", dest="partial", action="store_const", const="robust"
    )
    reader_switch.add_argument(
        "--weighted", dest="partial", action="store_const", const="weighted"
    )
    args = parser.parse_args()
    if args.replay:
        report = json.loads(args.out.read_text(encoding="utf8"))
        reader = Reader()
        with np.load(args.out.with_suffix(".npz"), allow_pickle=False) as snapshot:
            vars(reader).update(snapshot)
        for arm, returns in evaluate(report, reader).items():
            if arm == "initial_sha256":
                assert returns == report[arm]
            else:
                np.testing.assert_allclose(returns, report[arm], rtol=0, atol=1e-8)
        print("Replay matched.")
        sys.exit(0)
    if args.seed is None:
        parser.error("choose --seed for training or --replay for a frozen run")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = run(args.seed, args.mode, args.out, args.partial)
    with args.out.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
