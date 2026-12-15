"""Monte Carlo tree search for backgammon checker play."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field

from expectimax_backend.planner_api import GameState


@dataclass
class _Node:
    visits: int = 0
    value_sum: float = 0.0
    children: dict[int, _Node] = field(default_factory=dict)
    untried_actions: list[int] | None = None


class MCTSPlanner:
    """Choose an action or a full checker-play turn from a position with known dice.

    The simulation budget applies to each decision in the turn. OpenSpiel
    can represent a double as two successive decisions by the same player.
    Terminal scores are reduced to win (+1), loss (-1), or draw (0).
    An optional leaf evaluator estimates a nonterminal position's value from
    the requested player's perspective on the same [-1, 1] scale. When no
    evaluator is configured, leaves are evaluated by random playouts.
    An optional exact solver should leave the position untouched and return
    a legal action, or None when the position is outside its domain.
    """

    def __init__(
        self,
        simulations: int = 200,
        exploration: float = math.sqrt(2),
        seed: int | None = None,
        *,
        leaf_evaluator: Callable[[GameState, int], float] | None = None,
        exact_solver: Callable[[GameState], int | None] | None = None,
    ) -> None:
        if simulations < 1:
            raise ValueError("simulations must be positive")
        if not math.isfinite(exploration) or exploration < 0:
            raise ValueError("exploration must be finite and nonnegative")
        self.simulations = simulations
        self.exploration = exploration
        self._random = random.Random(seed)
        self._leaf_evaluator = leaf_evaluator
        self._exact_solver = exact_solver

    def step(self, state: GameState) -> int:
        """Return one legal action ID without changing the state."""
        if state.is_terminal() or state.is_chance_node():
            raise ValueError("expected a player decision after the dice roll")
        return self._search(state, state.current_player())

    def choose_turn(self, state: GameState) -> tuple[int, ...]:
        """Return the ordered action IDs for this turn without changing state."""
        if state.is_terminal() or state.is_chance_node():
            raise ValueError("expected a player decision after the dice roll")

        position = state.clone()
        player = position.current_player()
        actions = []
        while (
            not position.is_terminal()
            and not position.is_chance_node()
            and position.current_player() == player
        ):
            action = self._search(position, player)
            actions.append(action)
            position.apply_action(action)
        return tuple(actions)

    def _search(self, state: GameState, player: int) -> int:
        legal_actions = list(state.legal_actions())
        if len(legal_actions) == 1:
            return legal_actions[0]
        if self._exact_solver is not None:
            solved_action = self._exact_solver(state)
            if solved_action is not None:
                if solved_action not in legal_actions:
                    raise ValueError("the exact solver returned an illegal action")
                return solved_action

        self._random.shuffle(legal_actions)
        root = _Node(untried_actions=legal_actions)
        for _ in range(self.simulations):
            self._simulate(state.clone(), root, player)

        return max(
            root.children,
            key=lambda action: (
                root.children[action].visits,
                root.children[action].value_sum,
            ),
        )

    def _simulate(self, state: GameState, root: _Node, player: int) -> None:
        node = root
        path = [node]

        while not state.is_terminal():
            if state.is_chance_node():
                action = self._sample_chance(state)
            else:
                action = self._select_action(state, node, player)

            state.apply_action(action)
            child = node.children.get(action)
            if child is None:
                child = _Node()
                node.children[action] = child
                path.append(child)
                break
            node = child
            path.append(node)

        if self._leaf_evaluator is not None and not state.is_terminal():
            result = self._leaf_evaluator(state, player)
        else:
            result = self._rollout(state, player)
        for visited in path:
            visited.visits += 1
            visited.value_sum += result

    def _select_action(self, state: GameState, node: _Node, player: int) -> int:
        if node.untried_actions is None:
            node.untried_actions = list(state.legal_actions())
            self._random.shuffle(node.untried_actions)
        if node.untried_actions:
            return node.untried_actions.pop()

        # Values are stored from the root player's perspective. It is the
        # actual player to move, rather than tree depth, that sets the sign.
        sign = 1 if state.current_player() == player else -1
        log_visits = math.log(node.visits)

        def uct(action: int) -> float:
            child = node.children[action]
            mean = sign * child.value_sum / child.visits
            bonus = self.exploration * math.sqrt(log_visits / child.visits)
            return mean + bonus

        return max(node.children, key=uct)

    def _rollout(self, state: GameState, player: int) -> float:
        while not state.is_terminal():
            if state.is_chance_node():
                action = self._sample_chance(state)
            else:
                action = self._random.choice(state.legal_actions())
            state.apply_action(action)
        score = state.returns()[player]
        return math.copysign(1.0, score) if score else 0.0

    def _sample_chance(self, state: GameState) -> int:
        actions, probabilities = zip(*state.chance_outcomes())
        return self._random.choices(actions, weights=probabilities, k=1)[0]
