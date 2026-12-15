"""Replay the frozen OpenSpiel bear-off decisions from the repository root."""

import json
from pathlib import Path
import random

import pyspiel

from mcts.backgammon_evaluation import evaluate_openspiel
from mcts.bearoff import solve_openspiel_bearoff
from mcts import MCTSPlanner


def _value(state, player):
    return state.returns()[player] if state.is_terminal() else evaluate_openspiel(state, player)


def _greedy_action(state, seed):
    player = state.current_player()
    actions = state.legal_actions()
    random.Random(seed).shuffle(actions)
    return max(actions, key=lambda a: _value(state.child(a), player))


def main():
    dataset = Path(__file__).with_name("bearoff_positions.json")
    positions = json.loads(dataset.read_text())["positions"]
    game = pyspiel.load_game("backgammon(scoring_type=winloss_scoring)")
    regrets = {name: [] for name in ("greedy", "mcts200", "mcts1000", "mcts200_exact")}
    for fixture in positions:
        state = game.deserialize_state(fixture["serial_state"])
        expected = {int(action): value for action, value in fixture["values"].items()}
        before = state.serialize()
        seed = 94231 + fixture["sequence"]
        actions = {"greedy": _greedy_action(state, seed)}
        for name, budget, solver in (
            ("mcts200", 200, None),
            ("mcts1000", 1_000, None),
            ("mcts200_exact", 200, solve_openspiel_bearoff),
        ):
            planner = MCTSPlanner(
                simulations=budget, seed=seed, leaf_evaluator=evaluate_openspiel,
                exact_solver=solver,
            )
            actions[name] = planner.step(state)
        if state.serialize() != before:
            raise AssertionError("a planner changed the input position")
        best = max(expected.values())
        for name, action in actions.items():
            regrets[name].append(best - expected[action])

    if any(regret > 1e-12 for regret in regrets["mcts200_exact"]):
        raise AssertionError("the exact solver disagrees with a reference optimum")
    for name, values in regrets.items():
        optimal = sum(value < 1e-12 for value in values)
        print(f"{name:15} {optimal}/{len(values)} optimal  "
              f"mean regret {100 * sum(values) / len(values):.2f} pp  "
              f"worst {100 * max(values):.2f} pp")


if __name__ == "__main__":
    main()
