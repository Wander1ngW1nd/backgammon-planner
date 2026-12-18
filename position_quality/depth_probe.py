"""Stratified timing probe for the model.pt depth sweep."""
from pathlib import Path
import argparse

from .positions import PHASES
from .reference import read
from .run import run


def subset(rows):
    # First three decisions per group in the frozen random order, before seeing timings.
    return [r for phase in PHASES for r in [x for x in rows if x["phase"] == phase][:3]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = subset(read(Path(__file__).with_name("positions.jsonl")))
    run(rows, args.output, ["greedy-net", "expect1-net", "expect2-net"], 42)
