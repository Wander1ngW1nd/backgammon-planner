"""Play against an agent in the terminal.

    python -m bgbackend.play greedy
    python -m bgbackend.play random --human 1
"""

from __future__ import annotations

import argparse
import importlib
import random

from .agents import make_agent
from .engine import is_terminal, legal_moves_with_notation, render, result, sample_roll, start_game


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("agent")
    ap.add_argument("-m", "--module", action="append", default=[])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--human", type=int, default=0, choices=(0, 1), help="your player: 0 = x, 1 = o")
    args = ap.parse_args(argv)
    for m in args.module:
        importlib.import_module(m)

    rng = random.Random(args.seed)
    bot = make_agent(args.agent)
    state = start_game(rng)
    me = args.human
    print(f"You are {'x' if me == 0 else 'o'}.")
    while not is_terminal(state):
        roll = sample_roll(state, rng)
        options = legal_moves_with_notation(state, roll)
        print(render(state))
        who = "You" if state.turn == me else bot.name
        print(f"{who} rolled {roll[0]}-{roll[1]}")
        if state.turn == me:
            for i, (_, text) in enumerate(options):
                print(f"  {i:2d}: {text}")
            while True:
                pick = input("move #> ").strip()
                if pick.isdigit() and int(pick) < len(options):
                    state = options[int(pick)][0]
                    break
        else:
            choice = bot.choose(state, roll) if len(options) > 1 else options[0][0]
            print("  ->", dict((s, t) for s, t in options)[choice])
            state = choice
        print()
    print(render(state))
    pts = result(state) * (1 if me == 0 else -1)
    print("You win" if pts > 0 else "You lose", abs(pts), "point(s)")


if __name__ == "__main__":
    main()
