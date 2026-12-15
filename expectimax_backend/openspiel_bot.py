"""Use a checker-play planner as an OpenSpiel bot."""

import pyspiel

from .planner_api import Planner


class OpenSpielBot(pyspiel.Bot):
    """Adapt a planner to OpenSpiel's bot runners."""

    def __init__(self, planner: Planner) -> None:
        super().__init__()
        self._planner = planner

    def step(self, state: pyspiel.State) -> int:
        return self._planner.step(state)

    def restart_at(self, state: pyspiel.State) -> None:
        """Accept any starting position; the planner searches afresh on each step."""
