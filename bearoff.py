"""Exact small-race analysis for single-game backgammon without the cube."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from functools import lru_cache
import math
from typing import Protocol, cast

from expectimax_backend.planner_api import GameState


# Home layouts are counts on points 1 through 6, in order.
Home = tuple[int, ...]
_MAX_CHECKERS = 4
_BOARD_SIZE = 24
_HOME_SIZE = 6
_OPENSPIEL_BAR_POSITION = 100
_EMPTY_HOME = (0,) * _HOME_SIZE
_ROLLS = tuple(
    (low, high, 1 if low == high else 2)
    for low in range(1, 7)
    for high in range(low, 7)
)


class _OpenSpielGame(Protocol):
    def get_parameters(self) -> Mapping[str, int | bool | str]: ...


class _OpenSpielBackgammonState(GameState, Protocol):
    def board(self, player: int, position: int) -> int: ...
    def get_game(self) -> _OpenSpielGame: ...
    def move_number(self) -> int: ...


@lru_cache(maxsize=None)
def _play_die(home: Home, die: int) -> tuple[Home, ...]:
    """Generate legal one-die moves on an unobstructed home board."""
    if home == _EMPTY_HOME:
        return (home,)
    highest = next(point for point in range(_HOME_SIZE, 0, -1) if home[point - 1])
    moves = []
    for point in range(1, highest + 1):
        if not home[point - 1] or (point < die and point != highest):
            continue
        moved = list(home)
        moved[point - 1] -= 1
        if point > die:
            moved[point - die - 1] += 1
        moves.append(tuple(moved))
    return tuple(moves)


@lru_cache(maxsize=None)
def _after_roll(home: Home, low: int, high: int) -> frozenset[Home]:
    if low == high:
        orders = ((low,) * 4,)
    else:
        orders = ((low, high), (high, low))
    complete = set()
    for order in orders:
        positions = {home}
        for die in order:
            positions = {end for start in positions for end in _play_die(start, die)}
        complete.update(positions)
    return frozenset(complete)


@lru_cache(maxsize=None)
def _win_before_roll(own_home: Home, other_home: Home) -> float:
    """Win probability for the player about to roll, under optimal play.

    Each turn consumes at least one pip, so the recurrence is acyclic.
    For each revealed roll, minimize the opponent's next-roll probability.
    Then average those values using the roll probabilities.
    """
    if own_home == _EMPTY_HOME:
        return 1.0
    if other_home == _EMPTY_HOME:
        return 0.0
    total = 0.0
    for low, high, weight in _ROLLS:
        successors = _after_roll(own_home, low, high)
        if _EMPTY_HOME in successors:
            total += weight
        else:
            best = 1.0 - min(_win_before_roll(other_home, moved) for moved in successors)
            total += weight * best
    return total / 36


def _home_checkers(position: _OpenSpielBackgammonState, player: int) -> Home:
    points = range(23, 17, -1) if player == 0 else range(_HOME_SIZE)
    return tuple(position.board(player, point) for point in points)


def _small_home_race(state: GameState) -> tuple[Home, Home] | None:
    position = cast(_OpenSpielBackgammonState, state)
    homes = tuple(_home_checkers(position, player) for player in range(2))
    if any(not 1 <= sum(home) <= _MAX_CHECKERS for home in homes):
        return None
    for player in range(2):
        outside = range(18) if player == 0 else range(6, _BOARD_SIZE)
        if position.board(player, _OPENSPIEL_BAR_POSITION) or any(
            position.board(player, point) for point in outside
        ):
            return None
    return homes[0], homes[1]


def _turn_ends(state: GameState, player: int) -> Iterator[GameState]:
    # OpenSpiel may split the four checker moves of a double into two actions.
    if state.is_terminal() or state.is_chance_node():
        yield state
        return
    if state.current_player() != player:
        raise ValueError("expected a roll between players' checker moves")
    for action in state.legal_actions():
        child = state.clone()
        child.apply_action(action)
        yield from _turn_ends(child, player)


def _action_win_probabilities(state: GameState) -> dict[int, float] | None:
    if state.is_terminal() or state.is_chance_node():
        return None
    homes = _small_home_race(state)
    if homes is None:
        return None

    position = cast(_OpenSpielBackgammonState, state)
    parameters = position.get_game().get_parameters()
    remaining_pips = sum(
        point * count for home in homes for point, count in enumerate(home, start=1)
    )
    # The move number upper-bounds completed turns, even with split doubles.
    if parameters["hyper_backgammon"] or (
        position.move_number() + remaining_pips >= int(parameters["max_player_turns"])
    ):
        return None

    player = state.current_player()
    other_home = homes[1 - player]
    values = {}
    for action in state.legal_actions():
        child = state.clone()
        child.apply_action(action)
        best = 0.0
        for after in _turn_ends(child, player):
            if after.is_terminal():
                score = after.returns()[player]
                win = (1.0 + math.copysign(1.0, score)) / 2 if score else 0.5
            else:
                own_home = _home_checkers(cast(_OpenSpielBackgammonState, after), player)
                win = 1.0 - _win_before_roll(other_home, own_home)
            best = max(best, win)
        values[action] = best
    return values


def solve_openspiel_bearoff(state: GameState) -> int | None:
    """Choose a win-optimal OpenSpiel action when both players have 1–4 home checkers.

    The exact recurrence covers standard backgammon races without contact,
    using win/loss utility and a turn cap that cannot be reached in the race.
    """
    values = _action_win_probabilities(state)
    return max(values, key=values.__getitem__) if values else None
