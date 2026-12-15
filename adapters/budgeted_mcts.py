"""Danil's MCTS with a turn clock and an evaluation counter.

The tree policy, the contact-model leaf, and the bear-off solver are his.
This wrapper only stops the simulation loop and reports how many simulations
ran. A simulation is one evaluation. The exact bear-off solver is not counted.
``time_limit`` stops at 0.95 of the budget. ``max_evals`` is a hard cap on
simulations for the whole turn, including both halves of a double.
With neither budget the planner keeps his 200 simulations per decision.
"""

from __future__ import annotations

import time

from bgbackend import register

from mcts.bearoff import solve_openspiel_bearoff
from mcts.mcts import MCTSPlanner, _Node
from mcts.mcts_agent import MCTSAgent
from mcts.mcts_planner import _EVALUATORS


def _backend_simple_heuristic(state, player: int) -> float:
    """Shared backend heuristic, from ``player``'s point of view."""
    from bgbackend.engine import _make_state
    from bgbackend.evaluation import evaluate_for

    turn = state.current_player()
    if turn < 0:
        turn = 0
    return float(evaluate_for(_make_state(state, turn), player))


class _BudgetedPlanner(MCTSPlanner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._deadline = None
        self._max_evals = None
        self.eval_calls = 0

    def begin_turn(self, deadline: float | None, max_evals: int | None) -> None:
        self._deadline = deadline
        self._max_evals = max_evals
        self.eval_calls = 0

    def _out_of_budget(self, started: int) -> bool:
        if self._deadline is not None and time.perf_counter() >= self._deadline:
            return True
        if self._max_evals is not None:
            return self.eval_calls >= self._max_evals
        if self._deadline is not None:
            return False
        return self.eval_calls - started >= self.simulations

    def _search(self, state, player: int) -> int:
        legal_actions = list(state.legal_actions())
        if len(legal_actions) == 1:
            return legal_actions[0]
        if self._exact_solver is not None:
            solved_action = self._exact_solver(state)
            if solved_action is not None:
                if solved_action not in legal_actions:
                    raise ValueError("the exact solver returned an illegal action")
                return solved_action
        started = self.eval_calls
        if self._out_of_budget(started):
            return legal_actions[0]

        self._random.shuffle(legal_actions)
        root = _Node(untried_actions=legal_actions)
        while not self._out_of_budget(started):
            self._simulate(state.clone(), root, player)
            self.eval_calls += 1
        if not root.children:
            return legal_actions[0]
        return max(
            root.children,
            key=lambda action: (
                root.children[action].visits,
                root.children[action].value_sum,
            ),
        )


@register("mcts")
class BudgetedMCTSAgent(MCTSAgent):
    """``mcts`` in the shared registry. Default leaf is his contact model."""

    def __init__(
        self,
        variant: str = "contact-model",
        seed: int | None = None,
        time_limit: float | None = None,
        max_evals: int | None = None,
        simulations: int | None = None,
    ) -> None:
        self.time_limit = None if time_limit is None else float(time_limit)
        self.max_evals = None if max_evals is None else int(max_evals)
        self.simulations = 200 if simulations is None else int(simulations)
        self.last_eval_calls = 0
        self.leaf_source = "backend:simple" if variant == "simple" else f"danil:{variant}"
        self._planner = None
        super().__init__(variant=variant, seed=seed)

    def reset(self) -> None:
        # The runner reseeds ``self.rng`` after reset. Build the planner on
        # the first move of the game so the seed matches the mirrored dice.
        self._planner = None
        self.last_eval_calls = 0

    def choose(self, state, roll):
        if self._planner is None:
            if self._variant == "simple":
                evaluator = _backend_simple_heuristic
            elif self._variant in _EVALUATORS:
                evaluator = _EVALUATORS[self._variant]
            else:
                raise ValueError(f"Unknown MCTS variant {self._variant!r}")
            self._planner = _BudgetedPlanner(
                simulations=self.simulations,
                seed=self.rng.getrandbits(64),
                leaf_evaluator=evaluator,
                exact_solver=solve_openspiel_bearoff,
            )
        deadline = None
        if self.time_limit is not None:
            deadline = time.perf_counter() + 0.95 * self.time_limit
        self._planner.begin_turn(deadline, self.max_evals)
        move = MCTSAgent.choose(self, state, roll)
        self.last_eval_calls = self._planner.eval_calls
        return move
