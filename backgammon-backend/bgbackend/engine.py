"""Backgammon engine: a thin, search-friendly wrapper over OpenSpiel.

Conventions
-----------
* Players are 0 (OpenSpiel "x") and 1 (OpenSpiel "o").
* ``State`` is the position *before* the player ``state.turn`` rolls the dice.
  It is immutable and hashable, so it can be used as a dict key
  (transposition tables, caches, MCTS node maps).
* ``State.board`` is a tuple of 24 ints in absolute OpenSpiel coordinates:
  ``> 0`` = checkers of player 0, ``< 0`` = checkers of player 1.
  Player 0 moves from index 0 towards 23 and bears off past 23
  (home board = indices 18..23). Player 1 moves from 23 towards 0
  (home board = indices 0..5).
* A *move* is the whole turn for one roll (2 checker steps, 4 for doubles).
  ``legal_moves(state, roll)`` returns the distinct resulting ``State``s,
  so an agent simply picks one of them.
* A roll is a sorted pair ``(d1, d2)`` with ``d1 <= d2``.
* ``result(state)`` is from player 0's point of view: +1/+2/+3 for a
  win/gammon/backgammon of player 0, negative for player 1.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterable

import pyspiel

NUM_POINTS = 24
NUM_CHECKERS = 15

_GAME = pyspiel.load_game("backgammon", {"scoring_type": "full_scoring"})

Roll = tuple[int, int]

# ---------------------------------------------------------------------------
# Dice
# ---------------------------------------------------------------------------

#: The 21 distinct rolls with their probabilities (sum to 1).
ROLLS: tuple[tuple[Roll, float], ...] = tuple(
    ((a, b), (1 / 36 if a == b else 2 / 36))
    for a in range(1, 7)
    for b in range(a, 7)
)

#: Opening roll: doubles are impossible, the 15 other rolls are equally likely.
OPENING_ROLLS: tuple[tuple[Roll, float], ...] = tuple(
    (r, 1 / 15) for r, _ in ROLLS if r[0] != r[1]
)


def _parse_roll(text: str) -> tuple[int, int]:
    digits = text.split("roll: ")[1].rstrip(")")
    return int(digits[0]), int(digits[1])


def _build_outcome_maps() -> tuple[dict, dict]:
    """Map (player, roll) -> OpenSpiel chance action, for opening and normal rolls."""
    opening: dict[tuple[int, Roll], int] = {}
    s = _GAME.new_initial_state()
    for a, _ in s.chance_outcomes():
        text = s.action_to_string(pyspiel.PlayerId.CHANCE, a)
        starter = 0 if "X starts" in text else 1
        d1, d2 = _parse_roll(text)
        opening.setdefault((starter, tuple(sorted((d1, d2)))), a)

    normal: dict[Roll, int] = {}
    s.apply_action(s.chance_outcomes()[0][0])
    s.apply_action(s.legal_actions()[0])
    assert s.is_chance_node()
    for a, _ in s.chance_outcomes():
        d1, d2 = _parse_roll(s.action_to_string(pyspiel.PlayerId.CHANCE, a))
        normal.setdefault(tuple(sorted((d1, d2))), a)
    assert len(opening) == 30 and len(normal) == 21
    return opening, normal


_OPENING_ACTION, _ROLL_ACTION = _build_outcome_maps()


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class State:
    board: tuple[int, ...]          # 24 points, + for player 0, - for player 1
    bar: tuple[int, int]            # checkers on the bar, per player
    off: tuple[int, int]            # checkers borne off, per player
    turn: int                       # player who rolls next (meaningless if terminal)
    opening: bool = False           # True only before the very first roll
    _ps: Any = field(default=None, compare=False, hash=False, repr=False)

    # --- convenience ------------------------------------------------------
    def checkers(self, player: int) -> list[int]:
        """Checkers of ``player`` per point, indexed by *that player's* point
        number minus one: element 0 is the player's 1-point (last before
        bearing off), element 23 is the 24-point (start of the race)."""
        if player == 0:
            return [max(self.board[23 - i], 0) for i in range(NUM_POINTS)]
        return [max(-self.board[i], 0) for i in range(NUM_POINTS)]

    def pip_count(self, player: int) -> int:
        """Total pips ``player`` still has to move to bear everything off."""
        pts = self.checkers(player)
        return sum((i + 1) * n for i, n in enumerate(pts)) + 25 * self.bar[player]

    def __str__(self) -> str:
        return render(self)


# OpenSpiel's observation tensor encodes a point with n checkers in 4 units:
# n=1 -> (1,0,0,0), n=2 -> (0,1,0,0), n=3 -> (0,0,1,0), n>3 -> (0,0,0,n-3).
# Player 0 uses units 0..95, player 1 units 96..191; then
# 192 bar0, 193 off0, 194 turn0, 195 bar1, 196 off1, 197 turn1.


def _decode(t: list[float]) -> tuple[tuple[int, ...], tuple[int, int], tuple[int, int]]:
    board = []
    for i in range(0, 96, 4):
        a, b, c, d = t[i], t[i + 1], t[i + 2], t[i + 3]
        e, f, g, h = t[i + 96], t[i + 97], t[i + 98], t[i + 99]
        n0 = 3 + d if d else a + 2 * b + 3 * c
        n1 = 3 + h if h else e + 2 * f + 3 * g
        board.append(int(n0 - n1))
    return tuple(board), (int(t[192]), int(t[195])), (int(t[193]), int(t[196]))


def _make_state(ps: Any, turn: int, opening: bool = False) -> State:
    board, bar, off = _decode(ps.observation_tensor(0))
    return State(board, bar, off, turn, opening, ps)


def start_game(rng: random.Random | None = None, first_player: int | None = None) -> State:
    """Initial position. The opening player is random unless given."""
    rng = rng or random
    if first_player is None:
        first_player = rng.randrange(2)
    return _make_state(_GAME.new_initial_state(), first_player, opening=True)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def chance_outcomes(state: State) -> tuple[tuple[Roll, float], ...]:
    """Distribution of the next roll: 21 rolls, or 15 for the opening roll."""
    return OPENING_ROLLS if state.opening else ROLLS


def sample_roll(state: State, rng: random.Random | None = None) -> Roll:
    rng = rng or random
    if state.opening:
        a = rng.randint(1, 6)
        b = rng.randint(1, 6)
        while b == a:
            a, b = rng.randint(1, 6), rng.randint(1, 6)
        return (min(a, b), max(a, b))
    a, b = rng.randint(1, 6), rng.randint(1, 6)
    return (min(a, b), max(a, b))


def _roll_child(state: State, roll: Roll) -> Any:
    roll = (min(roll), max(roll))
    ps = state._ps.clone()
    if state.opening:
        ps.apply_action(_OPENING_ACTION[(state.turn, roll)])
    else:
        ps.apply_action(_ROLL_ACTION[roll])
    assert ps.current_player() == state.turn, "turn bookkeeping is out of sync"
    return ps


def _expand(ps: Any, path: tuple[int, ...], out: dict, seen: set) -> None:
    """Depth-first over the 1-2 OpenSpiel decisions that make one full move
    (doubles take two decisions). Identical positions, final or intermediate,
    are merged by OpenSpiel's observation string."""
    if ps.is_chance_node() or ps.is_terminal():
        key = ps.observation_string(0)
        if key not in out:
            out[key] = (ps, path)
        return
    for a in ps.legal_actions():
        child = ps.child(a)
        if child.is_player_node():          # second half of a double
            k = child.observation_string(0)
            if k in seen:
                continue
            seen.add(k)
        _expand(child, path + (a,), out, seen)


@lru_cache(maxsize=200_000)
def _legal(state: State, roll: Roll) -> tuple[tuple[State, tuple[int, ...]], ...]:
    if is_terminal(state):
        return ()
    found: dict = {}
    _expand(_roll_child(state, roll), (), found, set())
    nxt = 1 - state.turn
    res = []
    for ps, path in found.values():
        board, bar, off = _decode(ps.observation_tensor(0))
        res.append((State(board, bar, off, nxt, False, ps), path))
    return tuple(res)


def legal_moves(state: State, roll: Roll) -> list[State]:
    """Distinct positions reachable by a full legal move for ``roll``.

    Always non-empty for a non-terminal state: if no checker can move, the
    single element is the position with the turn passed to the opponent.
    Results are cached per (state, roll); call ``clear_cache()`` to free memory.
    """
    return [s for s, _ in _legal(state, (min(roll), max(roll)))]


def legal_moves_with_notation(state: State, roll: Roll) -> list[tuple[State, str]]:
    """Same as ``legal_moves`` plus human-readable notation, e.g. '24/23 13/8'.
    Point numbers are from the moving player's point of view; * marks a hit."""
    roll = (min(roll), max(roll))
    out = []
    for s, path in _legal(state, roll):
        ps = _roll_child(state, roll)
        parts = []
        for a in path:
            parts.append(ps.action_to_string(ps.current_player(), a).split(" - ", 1)[-1])
            ps.apply_action(a)
        out.append((s, " ".join(parts) or "pass"))
    return out


def is_terminal(state: State) -> bool:
    return state._ps.is_terminal()


def result(state: State) -> int:
    """Points won by player 0 (negative = player 1 won). 0 if not terminal
    or if OpenSpiel's 500-turn cap ended the game."""
    if not is_terminal(state):
        return 0
    return int(round(state._ps.returns()[0]))


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------


def render(state: State) -> str:
    """ASCII board (OpenSpiel's). x = player 0, o = player 1."""
    text = str(state._ps)
    head = text.split("Turn:")[0]
    who = "-" if is_terminal(state) else ("x" if state.turn == 0 else "o")
    return (
        f"{head}to roll: {who} | bar x={state.bar[0]} o={state.bar[1]} | "
        f"off x={state.off[0]} o={state.off[1]} | pips x={state.pip_count(0)} o={state.pip_count(1)}"
    )


def clear_cache() -> None:
    _legal.cache_clear()


__all__: Iterable[str] = [
    "State", "Roll", "ROLLS", "OPENING_ROLLS", "NUM_POINTS", "NUM_CHECKERS",
    "start_game", "chance_outcomes", "sample_roll", "legal_moves",
    "legal_moves_with_notation", "is_terminal", "result", "render", "clear_cache",
]
