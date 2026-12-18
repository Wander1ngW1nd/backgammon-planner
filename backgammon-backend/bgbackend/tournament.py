"""Games, mirrored matches and statistics.

Command line:

    python -m bgbackend.tournament greedy random -n 200 -j 4
    python -m bgbackend.tournament "my_agent:time_limit=0.5" greedy -n 500 -j 8 \
        -m myteam.my_agent --csv results.csv

Every pair of games uses the same dice seed with the seats swapped
("mirrored" games), which removes much of the luck from the comparison.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import math
import random
import time
from dataclasses import asdict, dataclass
from multiprocessing import Pool

from .agents import Agent, make_agent
from .engine import is_terminal, legal_moves, result, sample_roll, start_game

MAX_PLIES = 1000


@dataclass
class GameResult:
    points: int            # points for player 0 (negative = player 1 won); 0 = cut off
    plies: int
    time: tuple[float, float]   # total thinking time per player, s
    moves: tuple[int, int]      # number of decisions per player


def play_game(agent0: Agent, agent1: Agent, seed: int, verbose: bool = False) -> GameResult:
    """One game. Dice and the opening player come only from ``seed``."""
    rng = random.Random(seed)
    agents = (agent0, agent1)
    for a in agents:
        a.reset()
    state = start_game(rng)
    times, moves, plies = [0.0, 0.0], [0, 0], 0
    while not is_terminal(state) and plies < MAX_PLIES:
        roll = sample_roll(state, rng)
        options = legal_moves(state, roll)
        p = state.turn
        if len(options) == 1:
            choice = options[0]
        else:
            t = time.perf_counter()
            choice = agents[p].choose(state, roll)
            times[p] += time.perf_counter() - t
            moves[p] += 1
            if choice not in options:
                raise RuntimeError(f"{agents[p].name} made an illegal move with roll {roll}")
        if verbose:
            print(f"ply {plies}: player {p} rolled {roll}\n{choice}\n")
        state = choice
        plies += 1
    return GameResult(result(state), plies, tuple(times), tuple(moves))


# ---------------------------------------------------------------------------
# Matches
# ---------------------------------------------------------------------------


def _worker(task):
    spec_a, spec_b, seed, a_first, modules = task
    for m in modules:
        importlib.import_module(m)
    a, b = make_agent(spec_a), make_agent(spec_b)
    a.rng.seed(seed * 2 + 1)
    b.rng.seed(seed * 2 + 2)
    if a_first:
        g = play_game(a, b, seed)
        pts, ta, tb, ma, mb = g.points, g.time[0], g.time[1], g.moves[0], g.moves[1]
    else:
        g = play_game(b, a, seed)
        pts, ta, tb, ma, mb = -g.points, g.time[1], g.time[0], g.moves[1], g.moves[0]
    return dict(seed=seed, a_is_player0=a_first, points_a=pts, plies=g.plies,
                time_a=ta, time_b=tb, moves_a=ma, moves_b=mb)


def play_match(spec_a: str, spec_b: str, n_games: int = 100, seed: int = 0,
               jobs: int = 1, modules: tuple[str, ...] = ()) -> list[dict]:
    """``n_games`` games (rounded up to even), mirrored pairs, optionally parallel."""
    pairs = (n_games + 1) // 2
    tasks = [(spec_a, spec_b, seed + i, first, tuple(modules))
             for i in range(pairs) for first in (True, False)]
    if jobs > 1:
        with Pool(jobs) as pool:
            return pool.map(_worker, tasks, chunksize=1)
    for m in modules:
        importlib.import_module(m)
    return [_worker(t) for t in tasks]


def summarize(games: list[dict]) -> dict:
    """Win rate with Wilson 95% CI, points per game with 95% CI, time per move."""
    n = len(games)
    finished = [g for g in games if g["points_a"] != 0]
    wins = sum(g["points_a"] > 0 for g in finished)
    m = len(finished)
    z = 1.96
    if m:
        p = wins / m
        centre = (p + z * z / (2 * m)) / (1 + z * z / m)
        half = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / (1 + z * z / m)
    else:
        p = centre = half = float("nan")
    pts = [g["points_a"] for g in games]
    mean = sum(pts) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in pts) / max(n - 1, 1))
    ma = sum(g["moves_a"] for g in games) or 1
    mb = sum(g["moves_b"] for g in games) or 1
    return dict(
        games=n, unfinished=n - m, wins_a=wins, win_rate_a=p,
        win_rate_ci=(centre - half, centre + half),
        ppg_a=mean, ppg_ci=(mean - z * sd / math.sqrt(n), mean + z * sd / math.sqrt(n)),
        sec_per_move_a=sum(g["time_a"] for g in games) / ma,
        sec_per_move_b=sum(g["time_b"] for g in games) / mb,
        mean_plies=sum(g["plies"] for g in games) / n,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description="Mirrored backgammon match between two agents")
    ap.add_argument("agent_a")
    ap.add_argument("agent_b")
    ap.add_argument("-n", "--games", type=int, default=100)
    ap.add_argument("-s", "--seed", type=int, default=0)
    ap.add_argument("-j", "--jobs", type=int, default=1)
    ap.add_argument("-m", "--module", action="append", default=[],
                    help="module that registers extra agents (repeatable)")
    ap.add_argument("--csv", help="write per-game results here")
    args = ap.parse_args(argv)

    t = time.time()
    games = play_match(args.agent_a, args.agent_b, args.games, args.seed, args.jobs, tuple(args.module))
    s = summarize(games)
    print(f"{args.agent_a} vs {args.agent_b}: {s['games']} games in {time.time() - t:.0f} s")
    print(f"  win rate {args.agent_a}: {s['win_rate_a']:.3f} "
          f"(95% CI {s['win_rate_ci'][0]:.3f}-{s['win_rate_ci'][1]:.3f}), unfinished {s['unfinished']}")
    print(f"  points/game {args.agent_a}: {s['ppg_a']:+.3f} "
          f"(95% CI {s['ppg_ci'][0]:+.3f} to {s['ppg_ci'][1]:+.3f})")
    print(f"  s/move: {args.agent_a} {s['sec_per_move_a']:.4f}, {args.agent_b} {s['sec_per_move_b']:.4f}; "
          f"mean plies {s['mean_plies']:.0f}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(games[0]))
            w.writeheader()
            w.writerows(games)


if __name__ == "__main__":
    main()
