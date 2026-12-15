"""Heuristic checker-play evaluation with an adapter for OpenSpiel positions."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Protocol, cast

from expectimax_backend.planner_api import GameState


_BOARD_SIZE = 24
_PIPS_FROM_BAR = 25
_OPENSPIEL_BAR_POSITION = 100
_VALUE_SCALE = 25.0
_DIRECT_SHOT_PROBABILITY = tuple(1.0 - ((6 - faces) / 6) ** 2 for faces in range(7))


class _OpenSpielBackgammonState(GameState, Protocol):
    def board(self, player: int, position: int) -> int: ...


def evaluate_openspiel(state: GameState, player: int) -> float:
    """Evaluate an OpenSpiel backgammon position for use as a leaf evaluator."""
    position = cast(_OpenSpielBackgammonState, state)
    player_zero = tuple(position.board(0, point) for point in range(_BOARD_SIZE))
    player_one = tuple(position.board(1, point) for point in reversed(range(_BOARD_SIZE)))
    return evaluate_checkers(
        player_zero,
        player_one,
        position.board(0, _OPENSPIEL_BAR_POSITION),
        position.board(1, _OPENSPIEL_BAR_POSITION),
        player,
    )


def evaluate_checkers(
    player_zero: tuple[int, ...],
    player_one: tuple[int, ...],
    bar_zero: int,
    bar_one: int,
    player: int,
) -> float:
    """Score a nonterminal layout on [-1, 1] for the specified player.

    Each tuple holds that player's checker counts from their farthest point
    (24) to their nearest point (1). Borne-off checkers are omitted.
    """
    score = _checker_advantage(player_zero, player_one, bar_zero, bar_one)
    value = math.tanh(score / _VALUE_SCALE)
    return value if player == 0 else -value


@lru_cache(maxsize=32_768)
def _checker_advantage(
    player_zero: tuple[int, ...],
    player_one: tuple[int, ...],
    bar_zero: int,
    bar_one: int,
) -> float:
    pips_zero = _pip_count(player_zero, bar_zero)
    pips_one = _pip_count(player_one, bar_one)
    pip_lead = pips_one - pips_zero
    rear_zero = next(
        (point for point, count in enumerate(player_zero) if count), _BOARD_SIZE
    )
    rear_one = next(
        (point for point, count in enumerate(player_one) if count), _BOARD_SIZE
    )

    if bar_zero or bar_one or rear_zero + rear_one < _BOARD_SIZE:
        bonus_zero = _contact_bonus(player_zero, player_one[::-1], bar_one)
        bonus_one = _contact_bonus(player_one, player_zero[::-1], bar_zero)
        return 0.85 * pip_lead + bonus_zero - bonus_one

    # In a race, account for the work of bearing off and the last checker.
    remaining_lead = sum(player_one) - sum(player_zero)
    return pip_lead + 0.68 * remaining_lead + 0.20 * (rear_zero - rear_one)


def _pip_count(checkers: tuple[int, ...], on_bar: int) -> int:
    return (
        sum((_BOARD_SIZE - point) * count for point, count in enumerate(checkers))
        + _PIPS_FROM_BAR * on_bar
    )


def _point_masks(checkers: tuple[int, ...]) -> tuple[int, int, int]:
    occupied = closed = singles = 0
    for point, count in enumerate(checkers):
        bit = 1 << point
        if count:
            occupied |= bit
            if count == 1:
                singles |= bit
            else:
                closed |= bit
    return occupied, closed, singles


def _contact_bonus(
    checkers: tuple[int, ...], opponent_aligned: tuple[int, ...], opponent_bar: int
) -> float:
    _, closed, singles = _point_masks(checkers)
    opponent_occupied, _, _ = _point_masks(opponent_aligned)
    home_mask = closed >> 18
    home_points = home_mask.bit_count()
    blocks_in_path = closed
    if not opponent_bar:
        opponent_rear = max(opponent_occupied.bit_length() - 1, 0)
        blocks_in_path &= (1 << opponent_rear) - 1

    adjacent_blocks = blocks_in_path & (blocks_in_path >> 1)
    triples = adjacent_blocks & (adjacent_blocks >> 1)
    advanced_anchors = (closed & 0b111000).bit_count()
    exposure = _estimated_hit_cost(singles, opponent_occupied, opponent_bar, home_points)
    return (
        5.0 * home_points
        + 1.5 * (home_mask & 0b000111).bit_count()
        + 2.2 * adjacent_blocks.bit_count()
        + 1.6 * triples.bit_count()
        + 2.5 * advanced_anchors
        + opponent_bar * (3.0 + 0.22 * home_points**2)
        - 0.44 * exposure
        - 0.60 * singles.bit_count()
    )


def _estimated_hit_cost(
    singles: int, opponent_occupied: int, opponent_bar: int, closed_home: int
) -> float:
    """Approximate the pip cost of exposed checkers in contact positions."""
    cost = 0.0
    entry_fraction = (6 - closed_home) / 6
    while singles:
        bit = singles & -singles
        singles ^= bit
        point = bit.bit_length() - 1
        checkers_behind = opponent_occupied >> (point + 1)
        direct = _DIRECT_SHOT_PROBABILITY[(checkers_behind & 0b111111).bit_count()]
        long_shot = 0.08 if checkers_behind & 0b111111000000 else 0
        if opponent_bar:
            enter_hit = 1.0 / 3.0 - 1.0 / 36.0 if point >= 18 else 0.0
            movement_weight = 0.50 if opponent_bar == 1 else 0.12
            direct = enter_hit + (1 - enter_hit) * direct * entry_fraction * movement_weight
            long_shot *= entry_fraction * 0.30 if opponent_bar == 1 else 0
        cost += (point + 1) * (direct + long_shot * (1 - direct))
    return cost
