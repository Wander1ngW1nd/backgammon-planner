"""Generate reproducible full-turn decisions, before any agent or oracle scoring."""
import argparse
import json
import random
from pathlib import Path

import gnubg
import bgbackend as bg
from bgbackend.engine import _GAME, _make_state
from mcts.backgammon_evaluation import evaluate_openspiel
from mcts.experiments.gnubg_reference import ordered_board

PHASES = ("opening", "bar", "contact", "race", "bearoff")


def phase(state, turn):
    if turn < 6:
        return "opening"
    if any(state.bar):
        return "bar"
    rear = [max(i for i, n in enumerate(state.checkers(p), 1) if n) for p in (0, 1)]
    if sum(rear) > 24:
        return "contact"
    if rear[state.turn] <= 6:
        return "bearoff"
    return "race"


def key(state, player):
    return gnubg.position_id(ordered_board(state._ps, player))


def restore(row):
    ps = _GAME.new_initial_state()
    for action in row["history"]:
        ps.apply_action(action)
    state = _make_state(ps, row["player"], not row["history"])
    roll = tuple(row["roll"])
    if row["id"] != decision_id(state, roll):
        raise ValueError(f"Board mismatch for {row['id']}")
    return state, roll


def decision_id(state, roll):
    return f"{key(state, state.turn)}-{roll[0]}{roll[1]}"


def sample(count, seed):
    if count <= 0 or count % len(PHASES):
        raise ValueError("count must be a positive multiple of 5")
    quota = count // len(PHASES)
    buckets = {name: [] for name in PHASES}
    seen = set()
    for game in range(20 * count):
        rng = random.Random(seed + game)
        state = bg.start_game(rng)
        candidates = {name: [] for name in PHASES}
        bg.clear_cache()
        for turn in range(500):
            if bg.is_terminal(state):
                break
            roll = bg.sample_roll(state, rng)
            options = bg.legal_moves(state, roll)
            if len(options) > 1:
                group = phase(state, turn)
                if len(buckets[group]) < quota:
                    candidates[group].append((state, roll, turn, len(options)))
            if len(options) == 1 or rng.random() < 0.1:
                state = rng.choice(options)
            else:
                player = state.turn
                rng.shuffle(options)
                state = max(options, key=lambda s: (
                    s._ps.returns()[player] if bg.is_terminal(s)
                    else evaluate_openspiel(s._ps, player)
                ))
        for group, choices in candidates.items():
            rng.shuffle(choices)
            for s, dice, index, size in choices:
                ident = decision_id(s, dice)
                if ident in seen:
                    continue
                seen.add(ident)
                buckets[group].append(dict(id=ident, phase=group, game_seed=seed + game,
                    turn=index, roll=dice, player=s.turn, history=s._ps.history(),
                    choices=size, bar=list(s.bar), off=list(s.off)))
                break
        if len(seen) == count:
            rows = [r for bucket in buckets.values() for r in bucket]
            random.Random(seed).shuffle(rows)
            return rows
    raise RuntimeError("Insufficient unique decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=158321)
    args = parser.parse_args()
    rows = sample(args.count, args.seed)
    args.output.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
