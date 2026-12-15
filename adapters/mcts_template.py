"""Slot for the teammate MCTS agent.

Connect it from the shell in one line (the module must register the name ``mcts``):

    python evaluate.py --mcts-module your_package.mcts --games 20 --workers 1 --mode time

Or point this file at the class and pass ``--mcts-module adapters.mcts_template``.
Uncomment the import and assign the class:

    from your_package.mcts import MCTSAgent as TEAM_CLASS

The class has to be a ``bgbackend.Agent``:

* ``__init__(self, time_limit=None, max_evals=None, seed=None, **kwargs)``
* ``choose(state, roll)`` returns one element of ``legal_moves(state, roll)``
* set ``self.last_eval_calls`` on every decision (leaf evaluations or simulations)
* stop by ``0.95 * time_limit`` (``time.perf_counter``) and by ``max_evals``
* use ``self.rng`` only, so mirrored games share dice but not agent noise
"""

from __future__ import annotations

from bgbackend import register

# from your_package.mcts import MCTSAgent as TEAM_CLASS
TEAM_CLASS = None


def register_if_configured() -> None:
    """Register ``mcts`` when ``TEAM_CLASS`` is filled in. A no-op otherwise."""
    if TEAM_CLASS is None:
        return
    register("mcts")(TEAM_CLASS)


register_if_configured()
