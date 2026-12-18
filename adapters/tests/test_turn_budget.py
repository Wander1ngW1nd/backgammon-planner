"""Exercise the two real OpenSpiel decisions that make up a double."""

from itertools import count
from types import SimpleNamespace

import pytest

from bgbackend import legal_moves, start_game

from adapters import budgeted_mcts, openspiel_mcts
from adapters.turn_budget import decision_limits


@pytest.mark.parametrize("module", [budgeted_mcts, openspiel_mcts])
@pytest.mark.parametrize("roll, limits, expected", [
    ((6, 6), {"max_evals": 11}, [6, 5]),
    ((6, 6), {"max_evals": 10}, [5, 5]),
    ((6, 6), {"simulations": 6}, [6, 6]),
    ((6, 5), {"max_evals": 11}, [11]),
    ((6, 6), {"time_limit": 0.1}, None),
])
def test_search_counts(monkeypatch, module, roll, limits, expected):
    state = legal_moves(start_game(first_player=0), (3, 1))[0]
    counts = []
    if module is budgeted_mcts:
        agent = module.BudgetedMCTSAgent(variant="simple", seed=42, **limits)
        cls, method = module._BudgetedPlanner, "_search"
        counter = lambda planner: planner.eval_calls
    else:
        agent = module.OpenSpielMCTSAgent(seed=42, **limits)
        cls, method = module._BudgetMCTS, "mcts_search"
        counter = lambda bot: bot._counter[0]
    original = getattr(cls, method)

    def record(self, *args):
        before = counter(self)
        result = original(self, *args)
        counts.append(counter(self) - before)
        return result

    monkeypatch.setattr(cls, method, record)
    ticks = count()
    monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter=lambda: next(ticks) / 1000))
    assert agent.choose(state, roll) in legal_moves(state, roll)
    assert sum(counts) == agent.last_eval_calls
    if expected is None:
        assert len(counts) == 2 and all(n > 0 for n in counts)
        assert sum(counts) <= 95
    else:
        assert counts == expected


def test_second_decision_can_use_unused_first_share():
    assert decision_limits(1, 2, 11, first_half=True) == (1.95, 6)
    assert decision_limits(1, 2, 11, first_half=False) == (2.9, 11)
