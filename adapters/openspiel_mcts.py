"""OpenSpiel MCTS benchmark at a chosen simulation cap.

This is the external difficulty ladder (50 / 200 / 1000 simulations), not the
teammate agent. Each simulation scores one leaf with the shared heuristic, so
the same clock and evaluation cap used by expectimax can stop the search.
Attach the teammate agent with ``--mcts-module``.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pyspiel
from open_spiel.python.algorithms.mcts import MCTSBot, SearchNode

from bgbackend import Agent, evaluate, legal_moves, register, sample_roll, start_game
from bgbackend.engine import _make_state, _roll_child

_CHANCE = pyspiel.PlayerId.CHANCE


class _HeuristicEvaluator:
    """Shared heuristic, scaled into the game's point range."""

    def evaluate(self, state):
        value = evaluate(_make_state(state, 0))
        scaled = max(-1.0, min(1.0, value)) * 3.0
        return [scaled, -scaled]

    def prior(self, state):
        if state.is_chance_node():
            return state.chance_outcomes()
        actions = state.legal_actions(state.current_player())
        share = 1.0 / len(actions)
        return [(action, share) for action in actions]


class _BudgetMCTS(MCTSBot):
    """UCT loop from OpenSpiel with a stop check between simulations."""

    def __init__(self, *args, deadline, counter, counter_limit, **kwargs):
        super().__init__(*args, **kwargs)
        self._deadline = deadline
        self._counter = counter
        self._counter_limit = counter_limit

    def _stop(self) -> bool:
        if self._deadline is not None and time.perf_counter() >= self._deadline:
            return True
        return self._counter_limit is not None and self._counter[0] >= self._counter_limit

    def mcts_search(self, state):
        root = SearchNode(None, state.current_player(), 1)
        for _ in range(self.max_simulations):
            if self._stop():
                break
            visit_path, working_state = self._apply_tree_policy(root, state)
            if working_state.is_terminal():
                returns = list(working_state.returns())
                visit_path[-1].outcome = returns
                solved = self.solve
            else:
                returns = self.evaluator.evaluate(working_state)
                solved = False
            self._counter[0] += 1

            while visit_path:
                decision_node_idx = -1
                while visit_path[decision_node_idx].player == _CHANCE:
                    decision_node_idx -= 1
                target_return = returns[visit_path[decision_node_idx].player]
                node = visit_path.pop()
                node.total_reward += target_return
                node.explore_count += 1
                if solved and node.children:
                    player = node.children[0].player
                    if player == _CHANCE:
                        outcome = node.children[0].outcome
                        same = outcome is not None and all(
                            np.array_equal(child.outcome, outcome) for child in node.children
                        )
                        node.outcome = outcome if same else None
                        solved = same
                    else:
                        best = None
                        all_solved = True
                        for child in node.children:
                            if child.outcome is None:
                                all_solved = False
                            elif best is None or child.outcome[player] > best.outcome[player]:
                                best = child
                        proven = best is not None and (
                            all_solved or best.outcome[player] == self.max_utility
                        )
                        node.outcome = best.outcome if proven else None
                        solved = proven
            if root.outcome is not None:
                break
        return root


@register("os_mcts")
class OpenSpielMCTSAgent(Agent):
    """UCT agent. ``simulations`` is the cap for one checker decision."""

    def __init__(
        self,
        simulations: int = 50,
        time_limit: float | None = None,
        max_evals: int | None = None,
        seed: int | None = None,
        uct_c: float = math.sqrt(2),
    ):
        super().__init__(seed)
        self.simulations = int(simulations)
        self.time_limit = None if time_limit is None else float(time_limit)
        self.max_evals = None if max_evals is None else int(max_evals)
        self.uct_c = float(uct_c)
        self.last_eval_calls = 0
        self._warm_up()

    def reset(self) -> None:
        self.last_eval_calls = 0

    @classmethod
    def _warm_up(cls) -> None:
        """Pay OpenSpiel's first legal-action cost outside the move clock."""
        if getattr(cls, "_warmed", False):
            return
        cls._warmed = True
        import random

        rng = random.Random(0)
        state = start_game(rng)
        rolled = _roll_child(state, sample_roll(state, rng))
        list(rolled.legal_actions())
        rolled.observation_tensor(0)

    def choose(self, state, roll):
        start = time.perf_counter()
        deadline = None if self.time_limit is None else start + 0.95 * self.time_limit
        counter = [0]
        ps = _roll_child(state, roll)
        player = state.turn
        while not ps.is_terminal() and not ps.is_chance_node() and ps.current_player() == player:
            actions = list(ps.legal_actions())
            if len(actions) == 1:
                ps.apply_action(actions[0])
                continue
            remaining = None if self.max_evals is None else self.max_evals - counter[0]
            sims = self.simulations if remaining is None else min(self.simulations, remaining)
            timed_out = deadline is not None and time.perf_counter() >= deadline
            if sims <= 0 or timed_out:
                ps.apply_action(actions[0])
                continue
            ps.apply_action(self._search(ps, sims, deadline, counter))
        self.last_eval_calls = counter[0]
        return _match_move(state, roll, ps)

    def _search(self, ps, sims: int, deadline, counter: list) -> int:
        bot = _BudgetMCTS(
            ps.get_game(),
            self.uct_c,
            sims,
            _HeuristicEvaluator(),
            solve=False,
            random_state=np.random.RandomState(self.rng.randrange(2**31 - 1)),
            deadline=deadline,
            counter=counter,
            counter_limit=self.max_evals,
        )
        root = bot.mcts_search(ps)
        if not root.children:
            return ps.legal_actions()[0]
        return root.best_child().action


def _match_move(state, roll, ps):
    done = _make_state(ps, 1 - state.turn)
    for option in legal_moves(state, roll):
        if option.board == done.board and option.bar == done.bar and option.off == done.off:
            return option
    raise RuntimeError("OpenSpiel MCTS produced a position outside legal_moves")
