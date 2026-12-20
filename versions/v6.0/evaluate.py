"""Matched finite trajectories. Print exact trial counts as JSON for downstream checks."""

import json
from dataclasses import replace

from l1 import Config
from run_v60 import SCENES, run


SEEDS = tuple(range(2100, 2105))


def evaluate():
    panel = {}
    for scene in SCENES:
        cfg = Config(steps=3072 if scene == "return" else 1536)
        arms = {"v6": cfg, "root": replace(cfg, edits=False)}
        if scene == "joint":
            arms["one_tap"] = replace(cfg, degree=1)
        if scene == "return":
            arms["no_recall"] = replace(cfg, recall=False)
            arms["geometric"] = replace(cfg, geometric_risk=True)
        for name, variant in arms.items():
            rows = [run(variant, scene, seed) for seed in SEEDS]
            metrics = ("steps", "hits", "active", "active_hits", "work")
            totals = {field: sum(row[field] for row in rows) for field in metrics}
            totals["bound_runs"] = sum(row["active"] > 0 for row in rows)
            panel[scene + "/" + name] = dict(config=vars(variant), totals=totals, runs=rows)
    return panel


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, sort_keys=True))
