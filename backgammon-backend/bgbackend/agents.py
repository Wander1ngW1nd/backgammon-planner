"""Agent interface, baseline agents and the agent registry.

To add your agent:

    from bgbackend.agents import Agent, register

    @register("my_agent")
    class MyAgent(Agent):
        def __init__(self, time_limit: float = 1.0, seed: int | None = None): ...
        def choose(self, state, roll):
            ...  # must return one element of legal_moves(state, roll)

Then it can be used by name: ``python -m bgbackend.tournament my_agent greedy``.
Agents must use their own random generator (``self.rng``), never the
game's, so that mirrored tournaments get identical dice.
"""

from __future__ import annotations

import random
from typing import Callable

from .engine import Roll, State, legal_moves
from .evaluation import evaluate_for

AGENTS: dict[str, Callable[..., "Agent"]] = {}


def register(name: str):
    def deco(cls):
        AGENTS[name] = cls
        cls.name = name
        return cls
    return deco


def make_agent(spec: str) -> "Agent":
    """Build an agent from 'name' or 'name:key=value,key=value'
    (values are parsed as int/float when possible)."""
    name, _, args = spec.partition(":")
    kwargs = {}
    for item in filter(None, args.split(",")):
        k, v = item.split("=")
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        kwargs[k] = v
    if name not in AGENTS:
        raise KeyError(f"unknown agent {name!r}; known: {sorted(AGENTS)}")
    return AGENTS[name](**kwargs)


class Agent:
    name = "agent"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def choose(self, state: State, roll: Roll) -> State:
        """Return one element of ``legal_moves(state, roll)``.
        ``state.turn`` is the player this agent plays for."""
        raise NotImplementedError

    def reset(self) -> None:
        """Called before each game (clear trees, tables, ...)."""


@register("random")
class RandomAgent(Agent):
    def choose(self, state, roll):
        return self.rng.choice(legal_moves(state, roll))


@register("greedy")
class GreedyAgent(Agent):
    """1-ply: the move whose resulting position has the best heuristic value."""

    def choose(self, state, roll):
        me = state.turn
        return max(legal_moves(state, roll), key=lambda s: evaluate_for(s, me))
