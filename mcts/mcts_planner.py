"""Public configurations for running the backgammon MCTS planner in OpenSpiel."""

from mcts.backgammon_evaluation import evaluate_openspiel
from mcts.bearoff import solve_openspiel_bearoff
from mcts.contact_evaluation import evaluate_openspiel_contact
from mcts import MCTSPlanner

_EVALUATORS = {
    "contact-model": evaluate_openspiel_contact,
    "heuristic": evaluate_openspiel,
}


def make_openspiel_mcts(
    variant: str = "contact-model", seed: int | None = None
) -> MCTSPlanner:
    """Create the benchmarked 200-simulation agent with exact bear-off play.

    The default uses the learned contact value. Use "heuristic" for the
    hand-built evaluation used as the control.
    """
    try:
        evaluator = _EVALUATORS[variant]
    except KeyError:
        raise ValueError(f"Unknown MCTS variant {variant!r}") from None
    return MCTSPlanner(
        simulations=200, seed=seed, leaf_evaluator=evaluator,
        exact_solver=solve_openspiel_bearoff,
    )
