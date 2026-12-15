"""Play OpenSpiel backgammon with the Expectimax planner."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path
from random import Random

import pyspiel

from expectimax_backend.openspiel_bot import OpenSpielBot
from expectimax_backend.planner_api import GameState


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "expectimax_backend" / "epistmax_model.pt"

_POINTS = 24
_CHECKERS = 15
_BAR = 100  # OpenSpiel BackgammonState.board() bar index.


def _end_of_turn(
    state: pyspiel.BackgammonState, player: int
) -> Iterator[pyspiel.BackgammonState]:
    if state.is_terminal() or state.is_chance_node() or state.current_player() != player:
        yield state
        return
    for action in state.legal_actions():
        yield from _end_of_turn(state.child(action), player)


def _position(state: pyspiel.BackgammonState) -> tuple[int, ...]:
    # OpenSpiel player 0 moves up the board. Reverse the points so that
    # player 0 maps to C++ White, who moves toward point 0.
    own = [state.board(0, point) for point in reversed(range(_POINTS))]
    other = [state.board(1, point) for point in reversed(range(_POINTS))]
    bar0, bar1 = state.board(0, _BAR), state.board(1, _BAR)
    return (
        *(a - b for a, b in zip(own, other)),
        bar0, bar1, _CHECKERS - sum(own) - bar0, _CHECKERS - sum(other) - bar1,
    )


def _heuristic_value(position: tuple[int, ...], player: int) -> float:
    points = position[:_POINTS]
    white = sum((point + 1) * max(count, 0) for point, count in enumerate(points))
    black = sum((_POINTS - point) * max(-count, 0) for point, count in enumerate(points))
    white += (_POINTS + 1) * position[_POINTS]
    black += (_POINTS + 1) * position[_POINTS + 1]
    blot_penalty = 5
    white += blot_penalty * points.count(1)
    black += blot_penalty * points.count(-1)
    advantage = black - white if player == 0 else white - black
    return advantage / (_CHECKERS * (_POINTS + 1 + blot_penalty))


class ExpectimaxPlanner:
    """Choose a legal checker action with optional weights loaded once on construction."""

    def __init__(self, model_path: str | Path | None = None, *, depth: int = 0):
        if depth < 0:
            raise ValueError("Search depth must be nonnegative")
        if model_path is None and depth:
            raise ValueError("Search beyond the current turn requires a model")
        self._depth = depth
        self._model = None
        if model_path is not None:
            path = Path(model_path).expanduser().resolve(strict=True)
            import torch  # Load LibTorch libraries before importing the native extension.

            try:
                from expectimax_backend._backgammon_search import ModelSearch
            except ModuleNotFoundError as error:
                if error.name != "expectimax_backend._backgammon_search":
                    raise
                raise RuntimeError(
                    "Build the C++ evaluator with 'python -m expectimax_backend.build' "
                    "in the backgammon-planner directory"
                ) from error
            self._model = ModelSearch(str(path))

    def step(self, state: GameState) -> int:
        if not isinstance(state, pyspiel.BackgammonState):
            raise TypeError("ExpectimaxPlanner requires an OpenSpiel backgammon state")
        player = state.current_player()
        if player not in (0, 1):
            raise ValueError("Call step only when a player has a checker action")
        if state.get_game().get_parameters()["hyper_backgammon"]:
            raise ValueError("ExpectimaxPlanner requires standard 15-checker backgammon")

        actions = state.legal_actions()
        if len(actions) == 1:
            return actions[0]

        best_action, best_value = actions[0], float("-inf")
        positions: list[tuple[int, ...]] = []
        position_actions: list[int] = []
        for action in actions:
            for successor in _end_of_turn(state.child(action), player):
                if successor.is_terminal():
                    score = successor.returns()[player]
                else:
                    position = _position(successor)
                    if self._model is not None:
                        positions.append(position)
                        position_actions.append(action)
                        continue
                    score = _heuristic_value(position, player)
                if (score, -action) > (best_value, -best_action):
                    best_action, best_value = action, score

        if positions:
            index, score = self._model.best_successor(positions, 1 - player, self._depth)
            action = position_actions[index]
            if (score, -action) > (best_value, -best_action):
                best_action = action
        return best_action


def _show_board(state: pyspiel.BackgammonState) -> None:
    def row(cells: list[str]) -> str:
        return " ".join(cell.rjust(3) for cell in cells[:6]) + " | " + " ".join(
            cell.rjust(3) for cell in cells[6:]
        )

    checkers = [[state.board(player, point) for point in range(_POINTS)] for player in (0, 1)]
    cells = [f"X{x}" if x else f"O{o}" if o else "." for x, o in zip(*checkers)]
    print(row([str(point) for point in range(13, 25)]))
    print(row(cells[12:]))
    print(row(list(reversed(cells[:12]))))
    print(row([str(point) for point in range(12, 0, -1)]))
    for player, name in ((1, "You (O)"), (0, "Bot (X)")):
        bar = state.board(player, _BAR)
        off = _CHECKERS - sum(checkers[player]) - bar
        print(f"{name}   Bar {bar}   Off {off}")


def _play_human(game: pyspiel.Game, bot: OpenSpielBot, seed: int | None) -> None:
    state = game.new_initial_state()
    bot.restart_at(state)
    dice = Random(seed)
    print("You play O, moving from point 24 toward point 1. Enter q to quit.")
    while not state.is_terminal():
        if state.is_chance_node():
            outcomes, probabilities = zip(*state.chance_outcomes())
            state.apply_action(dice.choices(outcomes, weights=probabilities)[0])
            continue

        player = state.current_player()
        # Backgammon's observation ends with the active dice.
        first, second = map(int, state.observation_tensor(player)[-2:])
        if player == 0:
            action = bot.step(state)
            move = state.action_to_string(action).split(" - ")[-1]
            print(f"Bot (X), dice {first}-{second}, played {move} (Bot's point numbers).")
        else:
            print()
            _show_board(state)
            print(f"Your dice: {first}-{second}")
            actions = state.legal_actions()
            for number, action in enumerate(actions, 1):
                print(f"  {number:2}. {state.action_to_string(action).split(' - ')[-1]}")
            while True:
                choice = input("Move number or q: ").strip()
                if choice.lower() == "q":
                    return
                try:
                    number = int(choice)
                except ValueError:
                    number = 0
                if 1 <= number <= len(actions):
                    action = actions[number - 1]
                    break
                print(f"Enter a number from 1 to {len(actions)} or q.")
        state.apply_action(action)

    print()
    _show_board(state)
    bot_score, human_score = state.returns()
    print(f"Final score   You: {human_score:+g}   Bot: {bot_score:+g}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Play a game of OpenSpiel backgammon")
    model_options = parser.add_mutually_exclusive_group()
    model_options.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL_PATH,
        help="Checkpoint for player 0 (default: expectimax_backend/epistmax_model.pt)",
    )
    model_options.add_argument(
        "--no-model", action="store_true", help="Use the heuristic for computer players",
    )
    parser.add_argument("--play", action="store_true", help="Play against the bot in the terminal")
    parser.add_argument("--depth", type=int, default=0, help="Additional full turns to search")
    parser.add_argument("--seed", type=int, help="Set the dice seed (default: 42 in bot matches)")
    args = parser.parse_args()

    game = pyspiel.load_game("backgammon", {"scoring_type": "full_scoring"})
    model_path = None if args.no_model else args.model
    bot = OpenSpielBot(ExpectimaxPlanner(model_path, depth=args.depth))
    if model_path is not None:
        print(f"Player 0 model: {model_path}", flush=True)
    if args.play:
        try:
            _play_human(game, bot, args.seed)
        except (EOFError, KeyboardInterrupt):
            print("\nGame ended.")
        return
    bots = [bot, OpenSpielBot(ExpectimaxPlanner())]
    seed = 42 if args.seed is None else args.seed
    scores = pyspiel.evaluate_bots(game.new_initial_state(), bots, seed)
    print(f"Player 0: {scores[0]:+g}, player 1: {scores[1]:+g}")


if __name__ == "__main__":
    main()
