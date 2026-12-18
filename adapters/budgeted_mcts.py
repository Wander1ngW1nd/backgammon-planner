"""Tournament MCTS with a shared turn budget and exact bear-off play.

One simulation counts as one evaluation. The exact solver is outside the
evaluation count. Without a turn limit the agent uses its per-decision cap.
"""

from __future__ import annotations

import time

from bgbackend import register

from mcts.bearoff import solve_openspiel_bearoff
from mcts.mcts import MCTSPlanner, _Node
from mcts.mcts_agent import MCTSAgent
from mcts.mcts_planner import _EVALUATORS

from .turn_budget import decision_limits


def _backend_simple_heuristic(state, player: int) -> float:
    """Shared backend heuristic, from ``player``'s point of view."""
    from bgbackend.engine import _make_state
    from bgbackend.evaluation import evaluate_for

    turn = state.current_player()
    if turn < 0:
        turn = 0
    return float(evaluate_for(_make_state(state, turn), player))


class _BudgetedPlanner(MCTSPlanner):
    def begin_turn(self, roll, time_limit: float | None, max_evals: int | None) -> None:
        self._start = time.perf_counter()
        self._time_limit = time_limit
        self._max_evals = max_evals
        self._first_half = roll[0] == roll[1]
        self.eval_calls = 0

    def _search(self, state, player: int) -> int:
        deadline, ceiling = decision_limits(
            self._start, self._time_limit, self._max_evals, first_half=self._first_half
        )
        self._first_half = False
        if deadline is None and ceiling is None:
            ceiling = self.eval_calls + self.simulations

        legal_actions = list(state.legal_actions())
        if len(legal_actions) == 1:
            return legal_actions[0]
        if self._exact_solver is not None:
            solved_action = self._exact_solver(state)
            if solved_action is not None:
                if solved_action not in legal_actions:
                    raise ValueError("the exact solver returned an illegal action")
                return solved_action
        fallback = legal_actions[0]
        self._random.shuffle(legal_actions)
        root = _Node(untried_actions=legal_actions)
        while ceiling is None or self.eval_calls < ceiling:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            self._simulate(state.clone(), root, player)
            self.eval_calls += 1
        if not root.children:
            return fallback
        return max(
            root.children,
            key=lambda action: (
                root.children[action].visits,
                root.children[action].value_sum,
            ),
        )


@register("mcts")
class BudgetedMCTSAgent(MCTSAgent):
    """``mcts`` in the shared registry. The default variant uses the contact model."""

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
        self._planner.begin_turn(roll, self.time_limit, self.max_evals)
        move = MCTSAgent.choose(self, state, roll)
        self.last_eval_calls = self._planner.eval_calls
        return move
