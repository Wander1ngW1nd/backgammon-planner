"""Budgeted expectimax on the shared backend.

``leaf="network"`` calls Marcos's C++ search at depth 0, then depth 1.
Depth counts extra full turns after the current one. Depth 2 and above
are not called: that part of his search has no pruning and does not return.
There is no iterative deepening past depth 1.

``leaf="heuristic"`` is a separate Python expectiminimax. It scores leaves
with the shared heuristic and deepens until the clock or the evaluation
cap, using alpha-beta at decisions and Star2 at chance nodes.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

from bgbackend import Agent, chance_outcomes, evaluate_for, is_terminal, legal_moves, register, result

# Terminal results are ±1/±2/±3. The heuristic sits inside that interval.
_LO = -3.0
_HI = 3.0
# C++ depth argument. Never pass 2 or more.
_CPP_DEPTHS = (0, 1)

_ROOT = Path(__file__).resolve().parents[1]
_NATIVE_SO = _ROOT / "expectimax_backend"


class _BudgetExceeded(Exception):
    """The depth in progress ran out of time or evaluations."""


class _Budget:
    def __init__(self, deadline: float | None, max_evals: int | None):
        self.deadline = deadline
        self.max_evals = max_evals
        self.n = 0

    def charge(self, k: int = 1) -> None:
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            raise _BudgetExceeded
        if self.max_evals is not None and self.n + k > self.max_evals:
            raise _BudgetExceeded
        self.n += k


_MODEL_CACHE: dict[str, object] = {}
_NEW_MODEL = _ROOT / "expectimax_backend" / "model.pt"


@register("expectimax")
class ExpectimaxAgent(Agent):
    """Iterative-deepening expectimax.

    ``leaf="heuristic"`` is Python expectiminimax with Star2 on the shared heuristic.
    ``leaf="network"`` is Marcos's C++ search at depth 1 (``model.pt``).
    """

    def __init__(
        self,
        time_limit: float | None = None,
        max_evals: int | None = None,
        seed: int | None = None,
        max_depth: int = 4,
        model: str | None = None,
        leaf: str = "heuristic",
    ):
        super().__init__(seed)
        if leaf not in ("heuristic", "network"):
            raise ValueError("leaf must be 'heuristic' or 'network'")
        if time_limit is None and max_evals is None:
            time_limit = 1.0
        self.leaf = leaf
        self.time_limit = None if time_limit is None else float(time_limit)
        self.max_evals = None if max_evals is None else int(max_evals)
        # Python iterative deepening only. The C++ path ignores this and
        # stays inside ``_CPP_DEPTHS``.
        self.max_depth = max(1, int(max_depth))
        self.last_eval_calls = 0
        self.last_depth = 0
        self.leaf_source = "heuristic:star2"
        self._model_path = model
        self._model = None if leaf == "heuristic" else self._load_model()

    def reset(self) -> None:
        self.last_eval_calls = 0
        self.last_depth = 0

    def choose(self, state, roll):
        if self._model is None:
            return self._choose_heuristic(state, roll)
        return self._choose_network(state, roll)

    def _choose_network(self, state, roll):
        from epistmax_planer import _position

        moves = legal_moves(state, roll)
        start = time.perf_counter()
        deadline = None if self.time_limit is None else start + 0.95 * self.time_limit
        me = state.turn
        best = moves[0]
        used = 0
        finished = 0
        for depth in _CPP_DEPTHS:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            remaining = None if self.max_evals is None else self.max_evals - used
            if remaining is not None and remaining <= 0:
                break
            seconds = 0.0 if deadline is None else deadline - time.perf_counter()
            if deadline is not None and seconds <= 0:
                break
            candidate, spent, done = self._rank_native(
                moves, me, depth, seconds, remaining or 0, _position,
            )
            used += spent
            if not done or candidate is None:
                break
            best = candidate
            finished = depth
        self.last_eval_calls = used
        self.last_depth = finished
        return best

    def _rank_native(self, moves, perspective: int, depth: int, seconds: float, max_evals: int, encode):
        best_move = None
        best_value = float("-inf")
        batch = []
        batch_moves = []
        for move in moves:
            if is_terminal(move):
                score = float(result(move))
                value = score if perspective == 0 else -score
                if value > best_value:
                    best_value = value
                    best_move = move
            else:
                batch.append(encode(move._ps))
                batch_moves.append(move)
        if not batch:
            return best_move, 0, True
        index, score, evals, complete = self._model.best_successor_limited(
            batch, 1 - perspective, depth, float(seconds), int(max_evals)
        )
        if complete and (best_move is None or float(score) > best_value):
            best_move = batch_moves[int(index)]
        return best_move, int(evals), bool(complete)

    def _choose_heuristic(self, state, roll):
        moves = legal_moves(state, roll)
        start = time.perf_counter()
        deadline = None if self.time_limit is None else start + 0.95 * self.time_limit
        best = moves[0]
        used = 0
        finished_depth = 0
        for depth in range(self.max_depth):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            remaining = None if self.max_evals is None else self.max_evals - used
            if remaining is not None and remaining <= 0:
                break
            candidate, spent, done = self._search_root(state, roll, depth, deadline, remaining)
            used += spent
            if not done or candidate is None:
                break
            best = candidate
            finished_depth = depth + 1
        self.last_eval_calls = used
        self.last_depth = finished_depth
        return best

    def _search_root(self, state, roll, depth, deadline, remaining):
        budget = _Budget(deadline, remaining)
        me = state.turn
        best_move = None
        best_value = float("-inf")
        alpha = float("-inf")
        try:
            for move in legal_moves(state, roll):
                value, exact = self._value(move, depth, me, budget, alpha, math.inf)
                if exact and value > best_value:
                    best_value = value
                    best_move = move
                    alpha = value
        except _BudgetExceeded:
            return None, budget.n, False
        return best_move, budget.n, best_move is not None

    def _value(
        self, state, depth: int, perspective: int, budget: _Budget, alpha: float, beta: float,
    ) -> tuple[float, bool]:
        """Return ``(value, exact)`` from ``perspective``.

        A cutoff result is a bound: ``value <= alpha`` is an upper bound and
        ``value >= beta`` is a lower bound. A completed window is exact.
        """
        if is_terminal(state):
            budget.charge()
            score = float(result(state))
            value = score if perspective == 0 else -score
            return value, True
        if depth <= 0:
            budget.charge()
            return self._leaf(state, perspective), True
        return self._chance(state, depth, perspective, budget, alpha, beta)

    def _chance(
        self, state, depth: int, perspective: int, budget: _Budget, alpha: float, beta: float,
    ) -> tuple[float, bool]:
        """Star2 over dice, then alpha-beta over the resulting moves."""
        outcomes = list(chance_outcomes(state))
        if not outcomes:
            return 0.0, True
        count = len(outcomes)
        low = [_LO] * count
        high = [_HI] * count

        def totals() -> tuple[float, float]:
            floor = ceil = 0.0
            for index, (_, probability) in enumerate(outcomes):
                floor += probability * low[index]
                ceil += probability * high[index]
            return floor, ceil

        def search_outcome(index: int, window_low: float, window_high: float) -> None:
            probability = outcomes[index][1]
            if probability <= 0:
                low[index] = high[index] = 0.0
                return
            value, exact = self._roll_value(
                state, outcomes[index][0], depth - 1, perspective, budget, window_low, window_high,
            )
            if exact:
                low[index] = high[index] = value
            elif value >= window_high:
                low[index] = max(low[index], value)
                high[index] = _HI
            else:
                high[index] = min(high[index], value)
                low[index] = _LO

        for _tightening in range(2):
            floor, ceil = totals()
            if ceil <= alpha:
                return ceil, False
            if floor >= beta:
                return floor, False
            for index, (_, probability) in enumerate(outcomes):
                if math.isclose(low[index], high[index]):
                    continue
                if probability <= 0:
                    low[index] = high[index] = 0.0
                    continue
                floor, ceil = totals()
                others_low = floor - probability * low[index]
                others_high = ceil - probability * high[index]
                window_low = max(_LO, (alpha - others_high) / probability)
                window_high = min(_HI, (beta - others_low) / probability)
                if window_low >= window_high:
                    continue
                search_outcome(index, window_low, window_high)
                floor, ceil = totals()
                if ceil <= alpha:
                    return ceil, False
                if floor >= beta:
                    return floor, False

        for index in range(count):
            if math.isclose(low[index], high[index]):
                continue
            value, _exact = self._roll_value(
                state, outcomes[index][0], depth - 1, perspective, budget, -math.inf, math.inf,
            )
            low[index] = high[index] = value
        value = totals()[0]
        return value, alpha < value < beta

    def _roll_value(
        self, state, roll, depth: int, perspective: int, budget: _Budget, alpha: float, beta: float,
    ) -> tuple[float, bool]:
        moves = legal_moves(state, roll)
        if not moves:
            return 0.0, True
        maximizing = state.turn == perspective
        if maximizing:
            best = -math.inf
            exact = True
            window = alpha
            for move in moves:
                value, child_exact = self._value(move, depth, perspective, budget, window, beta)
                exact = exact and child_exact
                if value > best:
                    best = value
                if best >= beta:
                    return best, False
                window = max(window, best)
            return best, exact
        best = math.inf
        exact = True
        window = beta
        for move in moves:
            value, child_exact = self._value(move, depth, perspective, budget, alpha, window)
            exact = exact and child_exact
            if value < best:
                best = value
            if best <= alpha:
                return best, False
            window = min(window, best)
        return best, exact

    def _leaf(self, state, perspective: int) -> float:
        return evaluate_for(state, perspective)

    def _load_model(self):
        built = any(_NATIVE_SO.glob("_backgammon_search*.so")) or any(
            _NATIVE_SO.glob("_backgammon_search*.pyd")
        )
        if not built:
            raise RuntimeError(
                "The network Expectimax needs the C++ extension. "
                "Build it with 'python -m expectimax_backend.build'."
            )
        import torch  # noqa: F401  — load LibTorch before the extension.
        from expectimax_backend._backgammon_search import ModelSearch

        path = Path(self._model_path).expanduser() if self._model_path else _NEW_MODEL
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing value network checkpoint: {path}")
        cached = _MODEL_CACHE.get(str(path))
        if cached is None:
            cached = ModelSearch(str(path))
            _MODEL_CACHE[str(path)] = cached
        self.leaf_source = f"network:{path.name}"
        return cached
