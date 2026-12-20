"""Check all recorded seeds, recompute the selection and evidence, print Markdown."""

import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np


ROOT = Path(__file__).resolve().parent / "results"
TV = "NoisyTV_SwitchMirror"
ARMS = ("feedback", "open_loop", "permuted_tape")
PANELS = (
    ("Legacy RGB64", "Clean", "", range(5)),
    ("Legacy RGB64 with TV", TV, "", range(5)),
    ("Limited view with TV", TV, "partial", range(5, 10)),
    ("Weighted, paired TV rerun", TV, "weighted", range(5)),
    ("Weighted visibility with TV", TV, "weighted", range(10, 15)),
    ("Public settings RGB84", "RGB84", "", range(100, 110)),
    ("Robust, paired RGB84 rerun", "RGB84", "robust", range(100, 110)),
    ("Robust RGB84", "RGB84", "robust", range(110, 120)),
)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def stats(values):
    return f"{mean(values):.2f} ± {stdev(values):.2f}"


def verify(r, path):
    assert r["steps"] == 100_000 and len(r["training"]) == 100
    assert r["repeat"] == (8 if r["mode"] == "RGB84" else 4)
    assert r["eval_seed"] == r["seed"] + 10000
    assert [v[0] for v in r["phases"].values()] == [0, 56, 80, 92, 100]
    assert len(r["initial_sha256"]) == 10
    assert all(test["passed"] for test in r["code_checks"])
    assert all(len(r[k]) == 10 and all(0 <= v <= 1000 for v in r[k]) for k in ARMS)
    a = r["audit"]
    assert sum(a["trace"]) == a["hits"] and len(a["trace"]) == a["probes"] == 48
    wealth = 1 << 64
    for hit in a["trace"]:
        assert hit in (0, 1)
        wealth = wealth * (1 + 2 * hit) // 2
    assert (wealth >= 1 << 72) == a["pass_channel"] == (r["gain"] is not None)
    if not a["pass_channel"]:
        assert r["open_loop"] == r["feedback"] == r["permuted_tape"]
    shortlisted = sorted(range(8), key=lambda k: r["selection"][k][0], reverse=True)[:2]
    assert sum(map(len, r["selection"])) == 12
    assert r["chosen"] == max(shortlisted, key=lambda i: sum(r["selection"][i]))
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as reader:
        assert len(reader["ids"]) == r["signals"]
        assert sum(v.nbytes for v in reader.values()) == r["reader_bytes"]
        assert all(v.dtype.kind in "biu" for v in reader.values())


def cross(mode):
    grid = []
    for test in range(10000, 10005):
        x = read(ROOT / f"cross_{mode}_{test}.json")
        target = read(ROOT / f"{mode}_{test - 10000}.json")
        assert x["initial_sha256"] == target["initial_sha256"]
        assert x["returns"][str(test - 10000)] == target["feedback"]
        grid.append([x["returns"][str(j)] for j in range(5)])
    tensor = np.array(grid).transpose(1, 0, 2)
    assert tensor.shape == (5, 5, 10)
    print(f"\n### {mode}\n")
    print(
        "| Training seed | T10000 | T10001 | T10002 | T10003 | T10004 | All 50 episodes |"
    )
    print("|---|---|---|---|---|---|---|")
    for i, row in enumerate(tensor):
        cells = " | ".join(f"{v:.2f}" for v in row.mean(1))
        print(f"| {i} | {cells} | {stats(row.flatten().tolist())} |")
    s = tensor.mean(2).std(1, ddof=1)
    print(
        f"\nAcross test batches the sample SD of a fixed policy's ten-episode means ranges from {s.min():.2f} to {s.max():.2f}. Across the five policies, each evaluated on all 50 episodes, the result is {stats(tensor.mean((1, 2)).tolist())}."
    )


def main():
    print("# Frozen evaluation scores\n")
    print(
        "Each arm uses ten full episodes per run. Panel statistics use the mean and sample standard deviation of independent training-seed means. All failed grants count. Seconds include training and all three evaluations, excluding imports. Jobs ran concurrently.\n"
    )
    print(
        "| Protocol | Seeds | Deployed | Prefix only | Swapped tapes | Granted | Seconds per run |"
    )
    print("|---|---|---|---|---|---|---|")
    details = []
    for label, mode, sub, seeds in PANELS:
        rows = []
        for i in seeds:
            path = ROOT / sub / f"{mode}_{i}.json"
            report = read(path)
            assert report["seed"] == i and report["mode"] == mode
            assert (
                report.get("partial", False)
                == {
                    "": False,
                    "partial": True,
                    "weighted": "weighted",
                    "robust": "robust",
                }[sub]
            )
            verify(report, path)
            if (sub == "weighted" and i < 5) or (sub == "robust" and i < 110):
                old = read(ROOT / f"{mode}_{i}.json")
                assert old["initial_sha256"] == report["initial_sha256"]
                assert old["training"][:80] == report["training"][:80]
            rows.append(report)
            details.append((label, path, report))
        scores = " | ".join(stats([mean(r[k]) for r in rows]) for k in ARMS)
        granted = sum(r["audit"]["pass_channel"] for r in rows)
        print(
            f"| {label} | {seeds.start}–{seeds.stop - 1} | {scores} | {granted}/{len(rows)} | {stats([r['seconds'] for r in rows])} |"
        )
    print("\n## Run ledger\n")
    print(
        "Reported variability within each row uses the ten evaluation episodes. The paired files contain all returns and the frozen reader. Each audit used 48 signed probes.\n"
    )
    print(
        "| Protocol | Seed | Deployed | Prefix | Swapped | Strips | Probe hits | Grant | Time (s) |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for label, path, r in details:
        a = r["audit"]
        rel = path.relative_to(ROOT.parent).as_posix()
        print(
            f"| {label} | [{r['seed']}]({rel}) | {stats(r['feedback'])} | {mean(r['open_loop']):.2f} | {mean(r['permuted_tape']):.2f} | [{r['signals']}]({rel[:-5]}.npz) | {a['hits']} | {'yes' if a['pass_channel'] else 'no'} | {r['seconds']:.2f} |"
        )
    old = read(ROOT / "RGB84_107.json")
    repeat = read(ROOT / "robust/RGB84_107.json")
    verify(repeat, ROOT / "robust/RGB84_107.json")
    assert old["initial_sha256"] == repeat["initial_sha256"]
    assert old["training"][:80] == repeat["training"][:80]
    print(
        f"\n[Diagnostic rerun of seed 107](results/robust/RGB84_107.json) with robust selection, excluded from the fresh panel. The same first 80 training returns and test starts produced {repeat['audit']['hits']}/48 probe hits and {stats(repeat['feedback'])} deployed, following {stats(old['feedback'])} on the initial run."
    )
    print("\n## Crossed initial conditions\n")
    print(
        "Test columns use ten consecutive resets from each indicated stream. All policies in a column saw identical initial image hashes. The diagonal reproduces the primary panel and is counted only once."
    )
    cross("Clean")
    cross(TV)


if __name__ == "__main__":
    main()
