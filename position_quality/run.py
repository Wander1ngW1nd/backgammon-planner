"""Measure full turns on frozen positions without reading the reference scores."""
import argparse
import csv
from functools import lru_cache
import hashlib
from pathlib import Path
import random
from time import perf_counter_ns, process_time_ns

import bgbackend as bg
from bgbackend.engine import _make_state, _roll_child
from epistmax_planer import _heuristic_value, _position
from mcts.backgammon_evaluation import _checker_advantage, evaluate_checkers
from mcts.contact_evaluation import _network_value, evaluate_contact_checkers
from mcts.mcts import MCTSPlanner
from .positions import key, restore
from .reference import read

MODEL_PATH = Path(__file__).resolve().parents[1] / "expectimax_backend" / "model.pt"
VALUES = ("pip", "rich", "hybrid", "net")
DEFAULT = ["random"] + [f"{p}-{v}" for p in ("greedy", "expect1", "mcts") for v in VALUES] + ["rollout"]
AGENTS = DEFAULT + [f"expect2-{v}" for v in VALUES]


@lru_cache(maxsize=1)
def native():
    import torch
    torch.set_num_threads(1)
    from expectimax_backend import _backgammon_search
    return _backgammon_search


@lru_cache(maxsize=1)
def model():
    return native().ModelSearch(str(MODEL_PATH))


def evaluate(board, roller, kind):
    """Value for the next roller, with signed points in C++ orientation."""
    if kind == "pip":
        return _heuristic_value(board, roller)
    if kind == "net":
        # best_successor returns the previous player's value.
        return -model().best_successor([board], roller, 0)[1]
    zero = tuple(max(x, 0) for x in board[:24])
    one = tuple(max(-x, 0) for x in board[23::-1])
    if kind == "rich":
        return evaluate_checkers(zero[::-1], one[::-1], board[24], board[25], roller)
    if kind == "hybrid":
        return evaluate_contact_checkers(zero + (board[24],), one + (board[25],), roller, roller)
    raise ValueError(kind)


def search(options, kind, depth):
    """One canonical full-turn root, including both halves of a double."""
    player = 1 - options[0].turn
    live = [s for s in options if not bg.is_terminal(s)]
    scores = {}
    for s in options:
        if bg.is_terminal(s):
            v = s._ps.returns()[player]
            scores[s] = v if kind == "net" else (v > 0) - (v < 0)
    if live:
        boards = [_position(s._ps) for s in live]
        if kind == "net":
            i, value = model().best_successor(boards, 1 - player, depth)
            scores[live[i]] = value
        else:
            def batch(items, roller):
                return [evaluate(b, roller, kind) for b in items]
            values = native().custom_values(boards, 1 - player, depth, batch)
            scores.update((s, -v) for s, v in zip(live, values, strict=True))
    return max((s for s in options if s in scores), key=scores.get)


class PointMCTS(MCTSPlanner):
    """Use the same points utility as model.pt, scaled by 3 for UCT."""
    def _rollout(self, state, player):
        assert state.is_terminal()
        return state.returns()[player] / 3


def choose(state, roll, name, seed):
    if name == "random":
        return random.Random(seed).choice(bg.legal_moves(state, roll))
    if name == "rollout":
        agent = MCTSPlanner(seed=seed)
    else:
        planner, kind = name.split("-")
        if planner != "mcts":
            depth = {"greedy": 0, "expect1": 1, "expect2": 2}[planner]
            return search(bg.legal_moves(state, roll), kind, depth)

        @lru_cache(maxsize=None)
        def cached(board, roller):
            return evaluate(board, roller, kind)

        def leaf(ps, player):
            roller = (ps.child(ps.chance_outcomes()[0][0]).current_player()
                      if ps.is_chance_node() else ps.current_player())
            value = cached(_position(ps), roller)
            if kind == "net":
                value /= 3
            return value if player == roller else -value

        cls = PointMCTS if kind == "net" else MCTSPlanner
        agent = cls(seed=seed, leaf_evaluator=leaf)
    ps = _roll_child(state, roll)
    while not (ps.is_chance_node() or ps.is_terminal()):
        ps.apply_action(agent.step(ps))
    return _make_state(ps, 1 - state.turn)


def run(rows, output, agents, seed):
    with output.open("x", newline="") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(["id", "agent", "seed", "chosen", "ms", "cpu_ms"])
        for name in agents:
            print(name, flush=True)
            if name not in ("random", "rollout"):
                # Load libraries and weights before timing. No warmed position caches.
                s, r = restore(rows[0])
                choose(s, r, name.replace("expect2-", "greedy-"), seed)
            for row in rows:
                state, roll = restore(row)
                token = f"{seed}/{row['id']}".encode()
                local = int.from_bytes(hashlib.sha256(token).digest()[:8], "big")
                bg.clear_cache()
                _checker_advantage.cache_clear()
                _network_value.cache_clear()
                start = perf_counter_ns()
                cpu = process_time_ns()
                choice = choose(state, roll, name, local)
                cpu_ms = (process_time_ns() - cpu) / 1e6
                ms = (perf_counter_ns() - start) / 1e6
                if choice not in bg.legal_moves(state, roll):
                    raise ValueError((name, row["id"]))
                writer.writerow([row["id"], name, local, key(choice, state.turn),
                                 round(ms, 5), round(cpu_ms, 5)])
                dst.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--agents", nargs="+", choices=AGENTS, default=DEFAULT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(read(args.source)[:args.limit], args.output, args.agents, args.seed)
