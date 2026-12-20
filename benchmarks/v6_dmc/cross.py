"""Cross frozen training runs with independent test streams. No refitting."""

import argparse
import json
from pathlib import Path
import numpy as np

from run import HERE, Lane, MODES, episode, Reader


def evaluate_stream(root, mode, seed, panel):
    records = {}
    for train in panel:
        path = root / f"{mode}_{train}.json"
        report = json.loads(path.read_text(encoding="utf8"))
        reader = Reader()
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as saved:
            vars(reader).update(saved)
        gain = report["gain"]
        if gain is not None:
            gain = np.array(gain, dtype=np.int64)
        records[train] = report, reader, gain

    lanes = []
    results = {}
    for train, (report, reader, gain) in records.items():
        env = Lane(seed, mode, False)
        lanes.append(env)
        for _ in range(10):
            episode(env, report["prefix"], reader, gain)
        assert env.initial == lanes[0].initial
        if seed == report["eval_seed"]:
            np.testing.assert_allclose(
                env.returns, report["feedback"], rtol=0, atol=1e-8
            )
        results[train] = env.returns
        print(mode, train, seed, round(np.mean(env.returns), 3), flush=True)
    return dict(
        mode=mode, eval_seed=seed, initial_sha256=lanes[0].initial, returns=results
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--root", type=Path, default=HERE / "results")
    parser.add_argument("--eval-seed", type=int, required=True)
    parser.add_argument("--train-seeds", nargs="+", type=int, default=list(range(5)))
    args = parser.parse_args()
    target = args.root / f"cross_{args.mode}_{args.eval_seed}.json"
    if target.exists():
        raise FileExistsError(target)
    result = evaluate_stream(args.root, args.mode, args.eval_seed, args.train_seeds)
    with target.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
