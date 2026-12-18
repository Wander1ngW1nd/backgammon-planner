from collections import Counter
from pathlib import Path

import bgbackend as bg
from bgbackend.engine import _GAME
from mcts.experiments.gnubg_reference import check_board_orientation
from .positions import PHASES, key, restore, sample
from .reference import evaluate, read
from .report import score
from .run import MODEL_PATH, choose, evaluate as leaf, search, native, VALUES

ROOT = Path(__file__).parent


def test_frozen_corpus():
    rows = read(ROOT / "positions.jsonl")
    assert len({r["id"] for r in rows}) == 1000
    assert Counter(r["phase"] for r in rows) == {phase: 200 for phase in PHASES}
    for ply in (0, 2):
        refs = read(ROOT / f"gnu{ply}.jsonl")
        for r, ref in zip(rows, refs, strict=True):
            assert ref["id"] == r["id"] and ref["ply"] == ply
            assert len(ref["values"]) == r["choices"] > 1
            assert all(0 <= v <= 1 for v in ref["values"].values())


def test_roll_and_perspective():
    check_board_orientation(_GAME)
    rows = sample(10, 123)
    assert rows == sample(10, 123)
    for row in rows:
        ref = evaluate((row, 0))
        values = ref["values"]
        best, worst = max(values, key=values.get), min(values, key=values.get)
        assert score(row, ref, dict(chosen=best))["regret_pp"] == 0
        assert score(row, ref, dict(chosen=worst))["regret_pp"] == 100 * (values[best] - values[worst])


def test_double_full_turn():
    row = next(r for r in read(ROOT / "positions.jsonl")
               if r["roll"][0] == r["roll"][1] and r["phase"] == "opening")
    state, roll = restore(row)
    values = evaluate((row, 0))["values"]
    for name in ("random", "greedy-hybrid", "mcts-hybrid", "expect1-pip", "mcts-net"):
        choice = choose(state, roll, name, 1)
        assert choice in bg.legal_moves(state, roll)
        assert choice._ps.is_chance_node() or choice._ps.is_terminal()
        assert key(choice, state.turn) in values


def test_leaf_orientation_and_greedy():
    from epistmax_planer import _position, _heuristic_value
    from mcts.backgammon_evaluation import evaluate_openspiel
    from mcts.contact_evaluation import evaluate_openspiel_contact

    assert MODEL_PATH.name == "model.pt"
    rows = read(ROOT / "positions.jsonl")
    for p in (0, 1):
        for phase in ("contact", "race", "bar"):
            row = next(r for r in rows if r["player"] == p and r["phase"] == phase)
            state, roll = restore(row)
            options = bg.legal_moves(state, roll)
            for s in options:
                b = _position(s._ps)
                assert leaf(b, s.turn, "pip") == _heuristic_value(b, s.turn)
                assert leaf(b, s.turn, "rich") == evaluate_openspiel(s._ps, s.turn)
                assert leaf(b, s.turn, "hybrid") == evaluate_openspiel_contact(s._ps, s.turn)
            for kind in VALUES:
                selected = search(options, kind, 0)
                scores = {s: -leaf(_position(s._ps), s.turn, kind) for s in options}
                assert abs(scores[selected] - max(scores.values())) < 1e-5


def test_one_turn_expectation_against_openspiel():
    from epistmax_planer import _position, _heuristic_value
    row = next(r for r in read(ROOT / "positions.jsonl") if r["phase"] == "contact")
    state, roll = restore(row)
    pos = bg.legal_moves(state, roll)[0]
    value = 0.0
    for dice, prob in bg.ROLLS:
        value += prob * max(_heuristic_value(_position(s._ps), pos.turn)
                            for s in bg.legal_moves(pos, dice))
    def batch(items, player):
        return [leaf(b, player, "pip") for b in items]
    actual, = native().custom_values([_position(pos._ps)], pos.turn, 1, batch)
    assert abs(actual - value) < 1e-6


def test_summary_clocks_and_oracle():
    from .report import summarize
    r = dict(id="x", phase="race", game_seed=23, roll=[1, 2], choices=2)
    ref = dict(id="x", values={"a": 0.6, "b": 0.5}, ply=2)
    scored = [score(r, ref, dict(chosen=move, ms=ms, cpu_ms=ms / 2))
              for move, ms in zip("ab", [1, 3])]
    metrics = summarize(scored)
    assert metrics["mean_ms"] == 2 and metrics["mean_cpu_ms"] == 1
    assert abs(metrics["mean_pp"] - 5) < 1e-6


def test_search_effects():
    from .report import search_effects
    def results(numbers):
        return {i: dict(phase="race", chosen=str(n), regret_pp=n) for i, n in enumerate(numbers)}
    groups = {"greedy-net": results([1, 0, 0, 2]), "mcts-net": results([0, 2, 0, 2.01])}
    result = next(search_effects(groups))
    assert result["improved"] == result["worse"] == 1
    assert result["close"] == 2 and result["changed"] == 3
    assert result["mean_gain_pp"] < 0
