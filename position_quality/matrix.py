"""One matched experiment with 21 weighted rolls. Resume by position."""

import argparse
import csv
import math
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

from . import native
from .native import BUDGETS, ROOT, VALUES
from .reference import read


def variants():
    yield "random", "random", "pip", 0, 1, True
    for v in VALUES:
        yield "greedy-" + v, "full", v, 0, 1, True
        for d in (1, 2):
            yield f"expect{d}-{v}", "star2", v, d, 1, True
        for n in BUDGETS:
            yield f"mcts{n}-{v}", "uct", v, 0, n, True


def worker(task):
    row, path = task
    tmp = path.with_suffix(".tmp")
    native.measure([row], tmp, variants=list(variants()))
    tmp.replace(path)
    return row["id"]


def corpus():
    return read(ROOT / "positions.jsonl")


def run(directory, workers):
    directory.mkdir(parents=True, exist_ok=True)
    tasks = [(r, directory / f"{i:04d}.csv") for i, r in enumerate(corpus())]
    tasks = [(r, p) for r, p in tasks if not p.exists()]
    tasks.sort(key=lambda t: -t[0]["choices"])
    for _, p in tasks:
        if p.with_suffix(".tmp").exists():
            raise RuntimeError(f"Inspect incomplete worker output {p.with_suffix('.tmp')}")
    with get_context("spawn").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(worker, tasks), 1):
            if i % 25 == 0:
                print(i, len(tasks), flush=True)


def aggregate(directory, output):
    """Refuse incomplete or unpaired data. Average regret on individual decisions."""
    positions = corpus()
    refs = {r["id"]: r for r in read(ROOT / "gnu2.jsonl")}
    if len(positions) != len(refs) or {r["id"] for r in positions} != refs.keys():
        raise ValueError("Corpus and GNU position IDs differ")
    expected = {v[0]: v for v in variants()}
    data = {agent: [] for agent in expected}
    for i, row in enumerate(positions):
        with (directory / f"{i:04d}.csv").open() as f:
            moves = list(csv.DictReader(f))
        if len(moves) != len(expected) or {m["agent"] for m in moves} != expected.keys():
            raise ValueError(f"Incomplete or duplicate agents on {row['id']}")
        ref = refs[row["id"]]
        if ref["ply"] != 2 or len(ref["values"]) != row["choices"]:
            raise ValueError(f"Invalid reference for {row['id']}")
        best = max(ref["values"].values())
        for move in moves:
            name = move["agent"]
            n = expected[name][4]
            sims = int(move["simulations"])
            if name.startswith("mcts") and sims not in (n, 2 * n):
                raise ValueError(f"Unexpected simulation count {name}, {sims}")
            if move["id"] != row["id"] or move["chosen"] not in ref["values"]:
                raise ValueError(f"Invalid decision on {row['id']}")
            regret = 100 * (best - ref["values"][move["chosen"]])
            if not all(
                math.isfinite(float(move[k])) and float(move[k]) > 0 for k in ("ms", "cpu_ms")
            ):
                raise ValueError(f"Invalid time on {row['id']}")
            data[name].append(
                {
                    "id": row["id"],
                    "agent": name,
                    "chosen": move["chosen"],
                    "seed": move["seed"],
                    "regret_pp": regret,
                    "cpu_ms": move["cpu_ms"],
                    "wall_ms": move["ms"],
                }
            )
    output.mkdir(exist_ok=True, parents=True)
    summary = []
    with (output / "decisions.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(data["random"][0]), lineterminator="\n")
        writer.writeheader()
        for name, moves in data.items():
            writer.writerows(moves)
            summary.append(
                dict(
                    agent=name,
                    n=len(moves),
                    **{
                        k: mean(float(m[k]) for m in moves)
                        for k in ("regret_pp", "cpu_ms", "wall_ms")
                    },
                )
            )
    with (output / "means.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, help="Defaults to a matrix21 folder in the run directory")
    args = parser.parse_args()
    run(args.directory, args.workers)
    aggregate(args.directory, args.output or args.directory / "matrix21")
