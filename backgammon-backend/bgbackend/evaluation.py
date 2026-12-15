"""Heuristic evaluation h(s) in [-1, 1] from player 0's point of view.

This is a simple placeholder so that every agent works from day 1.
The owner of the heuristic replaces ``features`` and ``WEIGHTS``;
the signature ``evaluate(state) -> float`` must stay the same.
"""

from __future__ import annotations

import math

from .engine import State, is_terminal, result

FEATURE_NAMES = (
    "pip_diff",      # opponent pips - my pips, / 100
    "blots",         # my single checkers that can be hit (opp - mine)
    "bar",           # checkers on the bar (opp - mine)
    "home_points",   # points made (>=2 checkers) in my home board (mine - opp)
    "off",           # checkers borne off (mine - opp), / 15
)

WEIGHTS = (1.0, -0.15, -0.3, 0.12, 1.5)


def _side_features(s: State, p: int) -> tuple[float, int, int, int, int]:
    pts = s.checkers(p)                         # index 0 = my 1-point
    blots = sum(1 for n in pts if n == 1)
    home_points = sum(1 for n in pts[:6] if n >= 2)
    return s.pip_count(p), blots, s.bar[p], home_points, s.off[p]


def features(s: State, player: int = 0) -> tuple[float, ...]:
    """Feature vector from ``player``'s point of view (positive = good for them)."""
    me = _side_features(s, player)
    op = _side_features(s, 1 - player)
    return (
        (op[0] - me[0]) / 100.0,
        me[1] - op[1],
        me[2] - op[2],
        me[3] - op[3],
        (me[4] - op[4]) / 15.0,
    )


def evaluate(s: State) -> float:
    """h(s) in [-1, 1] for player 0. Terminal positions return result/3."""
    if is_terminal(s):
        return result(s) / 3.0
    x = sum(w * f for w, f in zip(WEIGHTS, features(s, 0)))
    return math.tanh(x)


def evaluate_for(s: State, player: int) -> float:
    """h(s) from ``player``'s point of view."""
    v = evaluate(s)
    return v if player == 0 else -v
