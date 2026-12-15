"""Interfaces for game states and checker-play planners."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class GameState(Protocol):
    """State API for a two-player, zero-sum game with explicit chance outcomes.

    Player IDs are 0 and 1. Terminal returns are indexed by player ID.
    Chance outcomes pair each legal chance action with its probability.
    """

    def clone(self) -> GameState: ...
    def is_terminal(self) -> bool: ...
    def is_chance_node(self) -> bool: ...
    def current_player(self) -> int: ...
    def legal_actions(self) -> Sequence[int]: ...
    def chance_outcomes(self) -> Sequence[tuple[int, float]]: ...
    def apply_action(self, action: int) -> None: ...
    def returns(self) -> Sequence[float]: ...


class Planner(Protocol):
    """Choose one action for the player to move."""

    def step(self, state: GameState) -> int:
        """Return a legal action ID from a player decision without changing state."""
        ...
