"""Generate contact positions and their static GNU Backgammon win probabilities."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import random

import numpy as np
import pyspiel

from mcts.backgammon_evaluation import evaluate_openspiel
from mcts.contact_evaluation import _in_contact, _oriented_checkers
from mcts.experiments.gnubg_reference import Board, check_board_orientation, win_probability

_GAME = pyspiel.load_game("backgammon(scoring_type=winloss_scoring)")
_GAME_COUNT = 1550
_GAME_SEED = 97883533
_RANDOM_ACTION_RATE = 0.18


def _collect_game(dice_seed: int, decision_seed: int) -> dict[Board, float]:
    dice = random.Random(dice_seed)
    decisions = random.Random(decision_seed)
    labels = {}
    state = _GAME.new_initial_state()

    while not state.is_terminal():
        if state.is_chance_node():
            options, weights = zip(*state.chance_outcomes())
            action = dice.choices(options, weights=weights, k=1)[0]
            if not state.is_initial_state():
                layout = _oriented_checkers(state)
                if _in_contact(*layout):
                    roller = state.child(action).current_player()
                    board = (layout[1 - roller], layout[roller])
                    labels[board] = win_probability(board)
        else:
            actions = state.legal_actions()
            player = state.current_player()
            decisions.shuffle(actions)
            action = actions[0]
            if decisions.random() >= _RANDOM_ACTION_RATE:
                action = max(actions, key=lambda a: _score_move(state.child(a), player))
        state.apply_action(action)
    return labels


def _score_move(state: pyspiel.State, player: int) -> float:
    if state.is_terminal():
        return state.returns()[player]
    return evaluate_openspiel(state, player)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Path for the teacher NPZ file")
    parser.add_argument("--workers", type=int, default=7, help="Number of self-play worker processes")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    check_board_orientation(_GAME)
    rng = random.Random(_GAME_SEED)
    # The original seed stream used a third draw for sampling reference fixtures.
    seeds = [tuple(rng.randrange(1, 2**31 - 1) for _ in range(3)) for _ in range(_GAME_COUNT)]
    labels = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(_collect_game, dice, decisions) for dice, decisions, _ in seeds]
        for count, game in enumerate(as_completed(jobs), start=1):
            labels.update(game.result())
            if count % 250 == 0:
                print(f"{count}/{_GAME_COUNT} games, {len(labels):,} unique boards", flush=True)

    boards = sorted(labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as file:
        np.savez_compressed(
            file,
            boards=np.asarray(boards, dtype=np.uint8),
            wins=np.asarray([labels[board] for board in boards], dtype=np.float32),
        )
    print(f"Saved {len(boards):,} labelled contact boards to {args.output}")


if __name__ == "__main__":
    main()
