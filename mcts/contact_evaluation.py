"""Contact evaluation distilled from offline GNU Backgammon reference positions."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Protocol, cast

import numpy as np

from mcts.backgammon_evaluation import evaluate_checkers
from expectimax_backend.planner_api import GameState


_CheckerCounts = tuple[int, ...]
_MODEL_WEIGHT = 0.60
_WEIGHT_NAMES = ("w1", "b1", "w2", "b2", "w3", "b3")
_POINT_FEATURES = np.array([
    [count >= 1, count >= 2, count >= 3, max(0, count - 3) / 3]
    for count in range(16)
], dtype=np.float32)
_PIP_WEIGHTS = np.arange(1, 26, dtype=np.float32)
_OPENSPIEL_BAR_POSITION = 100


class _OpenSpielContactState(GameState, Protocol):
    def board(self, player: int, position: int) -> int: ...
    def child(self, action: int) -> GameState: ...
    def is_initial_state(self) -> bool: ...


def _oriented_checkers(state: _OpenSpielContactState) -> tuple[_CheckerCounts, _CheckerCounts]:
    zero = tuple(state.board(0, point) for point in range(23, -1, -1)) + (
        state.board(0, _OPENSPIEL_BAR_POSITION),
    )
    one = tuple(state.board(1, point) for point in range(24)) + (
        state.board(1, _OPENSPIEL_BAR_POSITION),
    )
    return zero, one


def _in_contact(zero: _CheckerCounts, one: _CheckerCounts) -> bool:
    if zero[-1] or one[-1]:
        return True
    far_zero = next((point for point in range(23, -1, -1) if zero[point]), -1)
    far_one = next((point for point in range(23, -1, -1) if one[point]), -1)
    return far_zero + far_one >= 23


@lru_cache(maxsize=1)
def _weights() -> tuple[np.ndarray, ...]:
    with np.load(Path(__file__).with_name("contact_weights.npz")) as data:
        return tuple(data[name] for name in _WEIGHT_NAMES)


def _contact_features(boards: np.ndarray) -> np.ndarray:
    """Encode a batch of boards ordered as opponent, player on roll."""
    points = boards[:, :, :24]
    enc = _POINT_FEATURES[points].reshape(len(boards), -1)
    pips = (boards @ _PIP_WEIGHTS) / 167
    bar = boards[:, :, 24] / 3
    off = (15 - np.sum(boards, axis=-1)) / 15
    home = np.sum(points[:, :, :6] >= 2, axis=-1) / 6
    rear = np.max((boards != 0) * _PIP_WEIGHTS, axis=-1) / 25
    return np.concatenate((enc, pips, bar, off, home, rear), axis=1).astype(np.float32)


@lru_cache(maxsize=16_384)
def _network_value(opponent: _CheckerCounts, actor: _CheckerCounts) -> float:
    boards = np.array([[opponent, actor]], dtype=np.uint8)
    inputs = _contact_features(boards)[0]
    w1, b1, w2, b2, w3, b3 = _weights()
    first = np.maximum(0, inputs @ w1 + b1)
    second = np.maximum(0, first @ w2 + b2)
    return float(np.tanh((second @ w3 + b3)[0]))


def evaluate_contact_checkers(
    zero: _CheckerCounts, one: _CheckerCounts, roller: int | None, player: int
) -> float:
    """Evaluate for player using counts on each player's points 1–24, then the bar.

    Each side's points are measured from its own bear-off. Roller names the
    player on roll. A separated race or an unknown roller uses the ordinary
    checker evaluator. The search handles terminal results separately.
    """
    base = evaluate_checkers(zero[:24][::-1], one[:24][::-1], zero[-1], one[-1], player)
    if roller is None or not _in_contact(zero, one):
        return base

    opponent, actor = (one, zero) if roller == 0 else (zero, one)
    learned = _network_value(opponent, actor)
    if player != roller:
        learned = -learned
    return _MODEL_WEIGHT * learned + (1 - _MODEL_WEIGHT) * base


def evaluate_openspiel_contact(state: GameState, player: int) -> float:
    """Use the benchmarked 60/40 contact estimate as an OpenSpiel leaf evaluator."""
    position = cast(_OpenSpielContactState, state)
    zero, one = _oriented_checkers(position)

    roller = None
    if _in_contact(zero, one) and not position.is_initial_state():
        if position.is_chance_node():
            # A normal roll changes the dice and identifies the next player.
            roller = position.child(position.chance_outcomes()[0][0]).current_player()
        else:
            roller = position.current_player()
    return evaluate_contact_checkers(zero, one, roller, player)
