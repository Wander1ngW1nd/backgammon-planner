"""Register the Expectimax planner as a bgbackend agent (for the browser GUI and tournaments).

    PYTHONPATH=backgammon-backend python -m bgbackend.gui -m expectimax_agent

Agents:
    expectimax            model checkpoint + C++ search (needs 'python -m expectimax_backend.build')
    expectimax_heuristic  same planner with the built-in heuristic, needs only open_spiel
"""

from __future__ import annotations

from pathlib import Path

from bgbackend import Agent, legal_moves, register
from bgbackend.engine import _roll_child

from epistmax_planer import DEFAULT_MODEL_PATH, ExpectimaxPlanner


class _ExpectimaxAgent(Agent):
    def __init__(self, model_path: str | Path | None, depth: int = 0, seed: int | None = None):
        super().__init__(seed)
        self._planner = ExpectimaxPlanner(model_path, depth=depth)

    def choose(self, state, roll):
        # Both bgbackend and the planner use OpenSpiel backgammon, so the planner plays
        # the whole turn (two decisions on doubles) on the OpenSpiel state after the roll.
        ps = _roll_child(state, roll)
        while ps.is_player_node() and ps.current_player() == state.turn:
            ps.apply_action(self._planner.step(ps))

        key = ps.observation_string(0)
        moves = legal_moves(state, roll)
        for move in moves:
            if move._ps.observation_string(0) == key:
                return move
        raise RuntimeError("Expectimax move is not among legal_moves(state, roll)")


@register("expectimax")
class ExpectimaxAgent(_ExpectimaxAgent):
    def __init__(self, depth: int = 0, model: str = str(DEFAULT_MODEL_PATH), seed: int | None = None):
        super().__init__(model, depth, seed)


@register("expectimax_heuristic")
class ExpectimaxHeuristicAgent(_ExpectimaxAgent):
    def __init__(self, seed: int | None = None):
        super().__init__(None, 0, seed)
