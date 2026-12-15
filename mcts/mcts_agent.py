"""Register the MCTS planner with the shared bgbackend tournament runner."""

from bgbackend import Agent, Roll, State, legal_moves, register
from bgbackend.engine import _make_state, _roll_child

from mcts.mcts_planner import make_openspiel_mcts


@register("mcts")
class MCTSAgent(Agent):
    """Choose one full checker-play turn using the existing OpenSpiel MCTS."""

    def __init__(self, variant: str = "contact-model", seed: int | None = None) -> None:
        super().__init__(seed)
        self._variant = variant
        self.reset()

    def reset(self) -> None:
        # The tournament runner seeds the agent RNG before each game.
        self._planner = make_openspiel_mcts(self._variant, self.rng.getrandbits(64))

    def choose(self, state: State, roll: Roll) -> State:
        """Return the canonical successor for the given roll."""
        options = legal_moves(state, roll)
        if not options:
            raise ValueError("MCTS requires a nonterminal position")
        if len(options) == 1:
            return options[0]

        rolled = _roll_child(state, roll)
        for action in self._planner.choose_turn(rolled):
            rolled.apply_action(action)

        successor = _make_state(rolled, 1 - state.turn)
        for option in options:
            if option == successor:
                return option
        raise RuntimeError(f"MCTS did not reach a legal full-turn successor for roll {roll}")
