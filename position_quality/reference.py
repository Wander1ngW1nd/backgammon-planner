"""Score every distinct full-turn successor once, independently of the agents."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path

import bgbackend as bg
from bgbackend.engine import _GAME
from mcts.experiments.gnubg_reference import check_board_orientation, ordered_board, win_probability
from .positions import key, restore


def probability(child, player, ply):
    if bg.is_terminal(child):
        result = child._ps.returns()[player]
        return 1.0 if result > 0 else 0.0 if result < 0 else 0.5
    p = 1 - win_probability(ordered_board(child._ps, 1 - player), ply)
    # GNU 2-ply can overshoot at the endpoints by a few float32 ulps.
    if not -1e-6 <= p <= 1 + 1e-6:
        raise ValueError(f"Invalid GNU probability {p}")
    return min(1.0, max(0.0, p))


def evaluate(task):
    row, ply = task
    bg.clear_cache()
    state, roll = restore(row)
    options = bg.legal_moves(state, roll)
    values = {key(child, state.turn): probability(child, state.turn, ply) for child in options}
    if len(values) != row["choices"] or not all(0 <= p <= 1 for p in values.values()):
        raise ValueError(row["id"])
    return dict(id=row["id"], ply=ply, gnubg=version("gnubg"), values=values)


def read(path):
    with path.open() as src:
        return [json.loads(line) for line in src]


def generate(source, output, ply, workers):
    check_board_orientation(_GAME)
    rows = read(source)
    ids = [r["id"] for r in rows]
    existing = read(output) if output.exists() else []
    if (len(set(ids)) != len(ids) or ids[:len(existing)] != [r["id"] for r in existing]
            or any(r["ply"] != ply or r["gnubg"] != version("gnubg") for r in existing)):
        raise ValueError("Incompatible reference or duplicate positions. Use a fresh path.")
    tasks = [(r, ply) for r in rows[len(existing):]]
    with output.open("a") as dst, ProcessPoolExecutor(workers) as pool:
        for result in pool.map(evaluate, tasks):
            print(json.dumps(result, separators=(",", ":")), file=dst, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ply", type=int, choices=(0, 2), default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    generate(args.source, args.output, args.ply, args.workers)
