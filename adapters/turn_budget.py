"""Per-decision limits for OpenSpiel's split doubles."""

from __future__ import annotations


def decision_limits(start: float, time_limit: float | None, max_evals: int | None,
                    *, first_half: bool) -> tuple[float | None, int | None]:
    """Return an absolute deadline and a cumulative simulation ceiling.

    The first half of a double gets half the turn. The second can use all
    remaining resources, including savings from a forced first decision.
    """
    deadline = None
    if time_limit is not None:
        duration = 0.95 * time_limit
        deadline = start + (duration / 2 if first_half else duration)
    if first_half and max_evals is not None:
        max_evals = (max_evals + 1) // 2
    return deadline, max_evals
