"""Replay the frozen contact positions against GNU Backgammon's 2-ply reference."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
from statistics import mean

import gnubg
import numpy as np
import pyspiel

from mcts.experiments.compare_mcts import GAME, CheckedPlanner
from mcts.experiments.gnubg_reference import (
    CUBE, EVALUATION, Board, check_board_orientation, ordered_board, win_probability,
)
from mcts.mcts_planner import make_openspiel_mcts

_VARIANTS = ("heuristic", "contact-model")
_MAX_MEAN_MISS_PP = {"heuristic": 1.73, "contact-model": 0.62}


def _apply_gnu_move(board: Board, move: list[int]) -> Board:
    other, own = [list(side) for side in board]
    for source, target in zip(move[::2], move[1::2], strict=True):
        if not (1 <= source <= 25 and 0 <= target < 25 and own[source - 1] > 0):
            raise ValueError(f"Invalid GNU Backgammon checker move {source}/{target}")
        own[source - 1] -= 1
        if target:
            own[target - 1] += 1
            if other[24 - target] == 1:
                other[-1] += 1
                other[24 - target] = 0
    return tuple(other), tuple(own)


def _check_known_dice(state: pyspiel.State, children: list[pyspiel.State]) -> bool:
    history = state.full_history()
    roll = history[-1]
    if roll.player != pyspiel.PlayerId.CHANCE:
        return False

    before_roll = GAME.new_initial_state()
    for event in history[:-1]:
        before_roll.apply_action(event.action)
    description = before_roll.action_to_string(before_roll.current_player(), roll.action)
    digits = re.search(r"roll: ([1-6])([1-6])", description)
    if digits is None:
        raise ValueError(f"Could not read the OpenSpiel dice action: {description}")
    dice = tuple(map(int, digits.groups()))
    player = state.current_player()
    board = ordered_board(state, player)
    moves = gnubg.find_best_moves(board, CUBE, EVALUATION[0], dice)
    gnu_ends = {_apply_gnu_move(board, move["move"]) for move in moves}
    open_ends = {ordered_board(child, player) for child in children}
    if gnu_ends != open_ends:
        raise ValueError(f"Legal afterstates disagree for {dice}: GNU {len(gnu_ends)}, OpenSpiel {len(open_ends)}")
    best = max(1 - win_probability(result[::-1]) for result in open_ends)
    if not abs(best - (1 + moves[0]["score"]) / 2) < 2e-6:
        raise ValueError(f"The two GNU 0-ply checks disagree for dice {dice} and board {board}")
    return True


def _check_position(fixture: tuple[int, str]) -> dict:
    seed, serialized = fixture
    state = GAME.deserialize_state(serialized)
    player = state.current_player()
    options = {action: state.child(action) for action in state.legal_actions()}
    if not all(child.is_chance_node() or child.is_terminal() for child in options.values()):
        raise ValueError(f"Fixture {seed} contains an action that does not finish the turn")
    checked = _check_known_dice(state, list(options.values()))

    values = {}
    for action, child in options.items():
        if child.is_terminal():
            values[action] = (1 + child.returns()[player]) / 2
        else:
            values[action] = 1 - win_probability(ordered_board(child, 1 - player), 2)

    best = max(values.values())
    result = {
        "seed": seed,
        "best_gnu": best,
        "checked": checked,
        "alternatives": values,
    }
    for variant in _VARIANTS:
        action = CheckedPlanner(make_openspiel_mcts(variant, seed)).step(state)
        result[variant] = {
            "action": action,
            "value": values[action],
            "regret": best - values[action],
            "move": state.action_to_string(player, action),
        }
    return result


def _unseen_fixture_seeds(fixtures: list, teacher: Path) -> set[int]:
    with np.load(teacher) as data:
        teacher_boards = {board.tobytes() for board in data["boards"]}

    unseen = set()
    for seed, serialized in fixtures:
        state = GAME.deserialize_state(serialized)
        roller = 1 - state.current_player()
        children = (state.child(action) for action in state.legal_actions())
        boards = (
            np.asarray(ordered_board(child, roller), dtype=np.uint8).tobytes()
            for child in children if not child.is_terminal()
        )
        if all(board not in teacher_boards for board in boards):
            unseen.add(seed)
    return unseen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="Number of reference worker processes")
    parser.add_argument("--output", type=Path, help="Optional JSON file for the move scores")
    parser.add_argument("--teacher", type=Path, help="Also score fixtures with unseen immediate successors")
    parser.add_argument("--check", action="store_true", help="Check the published contact benchmark tolerances")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    check_board_orientation(GAME)
    fixtures = json.loads(Path(__file__).with_name("contact_positions.json").read_text())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_check_position, fixtures, chunksize=4))

    checked = sum(row["checked"] for row in results)
    print(f"GNU and OpenSpiel agreed on {checked} complete sets of legal moves")
    if args.check and (len(results), checked) != (120, 100):
        raise ValueError(f"Expected 120 fixtures and 100 cross-checked rolls, got {len(results)} and {checked}")

    unseen_successors = _unseen_fixture_seeds(fixtures, args.teacher) if args.teacher else set()
    for variant in _VARIANTS:
        regrets = [row[variant]["regret"] for row in results]
        near_best = sum(regret <= 0.001 for regret in regrets)
        miss = 100 * mean(regrets)
        print(f"{variant}  mean missed win probability {miss:.2f} pp, {near_best}/{len(results)} near best")
        if args.check and not miss <= _MAX_MEAN_MISS_PP[variant]:
            raise ValueError(f"{variant}: mean miss {miss:.4f} pp exceeds {_MAX_MEAN_MISS_PP[variant]} pp")
        if unseen_successors:
            selected = [row[variant]["regret"] for row in results if row["seed"] in unseen_successors]
            print(f"  {len(selected)} fixtures with unseen successors, mean miss {100 * mean(selected):.2f} pp")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
