"""Run from the repo root with PYTHONPATH=backgammon-backend in the MCTS environment."""

import argparse
import csv
import hashlib
import random
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, stdev

import bgbackend as bg
from position_quality.native import ROOT, prepare, setup
from position_quality.positions import restore
from position_quality.reference import read

SEEDS = range(42, 50)
BUDGETS = (50, 5000)


def initialize():
    global obj
    obj = setup()


def run(row):
    args, ids, *_ = prepare(row)
    state, roll = restore(row)
    # Number of action edges under a full turn across 21 unordered rolls.
    widths = []
    for option in bg.legal_moves(state, roll):
        if not bg.is_terminal(option):
            widths.append(
                sum(
                    len(option._ps.child(i).legal_actions())
                    for i in [*range(0, 30, 2), *range(30, 36)]
                )
            )
    choices = []
    for seed in SEEDS:
        token = f"{seed}/{row['id']}".encode()
        local = int.from_bytes(hashlib.sha256(token).digest()[:8], "big")
        mt = random.Random(local).getstate()[1]
        for n in BUDGETS:
            i, _, _ = obj.run(*args, "uct", "net", 0, n, mt, True, row["turn"])
            choices.append(ids[i])
    return row, mean(widths) if widths else 0, choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/phases"))
    parser.add_argument("--decisions", type=Path, default=ROOT / "matrix21/decisions.csv")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = read(ROOT / "positions.jsonl")
    refs = {r["id"]: r["values"] for r in read(ROOT / "gnu2.jsonl")}
    with args.decisions.open() as f:
        baseline = {(r["id"], r["agent"]): r["chosen"] for r in csv.DictReader(f)}
    phases = defaultdict(list)
    with (
        get_context("spawn").Pool(5, initializer=initialize) as pool,
        (args.output / "phase_runs.csv").open("w") as f,
    ):
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["id", "phase", "reply_edges"] + [f"n{n}_seed{s}" for s in SEEDS for n in BUDGETS]
        )
        for row, width, choices in pool.imap(run, rows):
            k = row["id"]
            values = refs[k]
            losses = [100 * (max(values.values()) - values[c]) for c in choices]
            for i, n in enumerate(BUDGETS):
                if choices[i] != baseline[k, f"mcts{n}-net"]:
                    raise ValueError(f"Seed 42 differs for {k} at {n} simulations. "
                                     "Pass --decisions from the same local matrix run.")
            w.writerow([k, row["phase"], round(width, 5), *losses])
            phases[row["phase"]].append(
                [
                    width,
                    mean(losses[::2]),
                    mean(losses[1::2]),
                    stdev(losses[::2]),
                    stdev(losses[1::2]),
                ]
            )
    with (args.output / "phase_means.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["phase", "edges", "mean50", "mean5000", "sd50", "sd5000"])
        for phase in ("opening", "bar", "contact", "race", "bearoff"):
            assert len(phases[phase]) == 200
            w.writerow([phase, *map(mean, zip(*phases[phase]))])


if __name__ == "__main__":
    main()
