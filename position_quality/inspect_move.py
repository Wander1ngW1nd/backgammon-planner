"""Show an agent's decision and GNU alternatives in checker notation."""
import argparse
from pathlib import Path

from bgbackend import legal_moves_with_notation
from .positions import key, restore
from .reference import read


def describe(ident, chosen=None, ply=2):
    root = Path(__file__).parent
    row = next(r for r in read(root / "positions.jsonl") if r["id"] == ident)
    ref = next(r for r in read(root / f"gnu{ply}.jsonl") if r["id"] == ident)
    state, roll = restore(row)
    print(state)
    print(row["phase"], "roll", roll)
    moves = legal_moves_with_notation(state, roll)
    for child, notation in sorted(moves, key=lambda x: -ref["values"][key(x[0], state.turn)]):
        end = key(child, state.turn)
        print("*" if end == chosen else " ", f'{ref["values"][end]:7.2%}', end, notation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("--chosen")
    parser.add_argument("--ply", type=int, choices=(0, 2), default=2)
    args = parser.parse_args()
    describe(args.id, args.chosen, args.ply)
