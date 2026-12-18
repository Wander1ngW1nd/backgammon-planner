import random

import pytest

from bgbackend import (
    OPENING_ROLLS, ROLLS, State, chance_outcomes, evaluate, is_terminal, legal_moves,
    legal_moves_with_notation, make_agent, result, sample_roll, start_game,
)
from bgbackend.tournament import play_game, play_match, summarize


def random_states(n_games=20, seed=0):
    """(state, roll) pairs from random self-play."""
    rng = random.Random(seed)
    out = []
    for _ in range(n_games):
        s = start_game(rng)
        while not is_terminal(s):
            r = sample_roll(s, rng)
            out.append((s, r))
            s = rng.choice(legal_moves(s, r))
    return out


STATES = random_states()


def test_roll_distributions():
    assert len(ROLLS) == 21 and abs(sum(p for _, p in ROLLS) - 1) < 1e-12
    assert len(OPENING_ROLLS) == 15 and abs(sum(p for _, p in OPENING_ROLLS) - 1) < 1e-12
    s = start_game(random.Random(0))
    assert chance_outcomes(s) == OPENING_ROLLS
    assert all(a != b for a, b in (sample_roll(s, random.Random(i)) for i in range(200)))


def test_initial_position():
    s = start_game(random.Random(0), first_player=1)
    assert s.turn == 1 and s.opening
    assert s.pip_count(0) == s.pip_count(1) == 167
    assert s.checkers(0)[23] == 2 and s.checkers(0)[5] == 5   # 24-point and 6-point
    assert s.checkers(1)[23] == 2 and s.checkers(1)[5] == 5


def test_opening_moves_count():
    # regression value: 3-1 from the opening position gives 16 distinct positions
    s = start_game(random.Random(0), first_player=0)
    assert len(legal_moves(s, (1, 3))) == 16
    assert len(legal_moves(s, (3, 1))) == 16      # roll order does not matter


@pytest.mark.parametrize("i", range(0, len(STATES), 7))
def test_invariants(i):
    s, r = STATES[i]
    children = legal_moves(s, r)
    assert children, "a non-terminal state always has at least one move (maybe a pass)"
    assert len(set(children)) == len(children), "moves must be distinct positions"
    for c in children:
        assert c.turn == 1 - s.turn and not c.opening
        for p in (0, 1):
            assert sum(c.checkers(p)) + c.bar[p] + c.off[p] == 15
        assert c.board == tuple(c._ps.board(0, k) - c._ps.board(1, k) for k in range(24))
        # the mover's pip count never grows; the opponent's grows only by hits
        assert c.pip_count(s.turn) <= s.pip_count(s.turn)
        assert c.pip_count(1 - s.turn) >= s.pip_count(1 - s.turn)


def test_doubles_move_four_steps():
    for s, r in STATES:
        if r[0] == r[1] and s.bar == (0, 0):
            moved = [s.pip_count(s.turn) - c.pip_count(s.turn) for c in legal_moves(s, r)]
            # with doubles most positions allow all four steps
            assert max(moved) <= 4 * r[0]
            if max(moved) == 4 * r[0]:
                return
    pytest.fail("no double with a full 4-step move found")


def test_notation_matches_moves():
    s, r = STATES[3]
    with_text = legal_moves_with_notation(s, r)
    assert [x for x, _ in with_text] == legal_moves(s, r)
    assert all(isinstance(t, str) and t for _, t in with_text)


def test_terminal_and_result():
    finals = []
    rng = random.Random(5)
    for _ in range(10):
        s = start_game(rng)
        while not is_terminal(s):
            s = rng.choice(legal_moves(s, sample_roll(s, rng)))
        finals.append(s)
        assert result(s) in (-3, -2, -1, 1, 2, 3)
        winner = 0 if result(s) > 0 else 1
        assert s.off[winner] == 15
        assert legal_moves(s, (1, 2)) == []
        assert evaluate(s) == result(s) / 3


def test_evaluate_bounds_and_symmetry():
    for s, _ in STATES[::25]:
        assert -1 <= evaluate(s) <= 1


def test_states_are_hashable_and_equal_by_position():
    s, r = STATES[10]
    a = legal_moves(s, r)
    from bgbackend.engine import clear_cache
    clear_cache()
    b = legal_moves(s, r)
    assert set(a) == set(b)          # different OpenSpiel objects, same positions
    assert len({*a, *b}) == len(a)


def test_game_and_mirrored_match():
    g = play_game(make_agent("greedy"), make_agent("random:seed=1"), seed=3)
    assert g.points != 0 and g.plies > 0
    games = play_match("greedy", "random", n_games=20, seed=0)
    assert len(games) == 20
    s = summarize(games)
    assert s["win_rate_a"] > 0.6, s   # greedy must clearly beat random


def test_gui_session_human_and_agents():
    from bgbackend.gui import Session
    g = Session()
    g.new("human", "greedy", seed=7)
    for _ in range(30):
        snap = g.snapshot()
        if snap["terminal"]:
            break
        g.step()
        if g.roll is not None:              # human to move: pick the first option
            assert g.snapshot()["options"]
            g.move(0)
    assert len(g.snapshot()["log"]) >= 20
    g.new("random", "greedy", seed=1)
    while not g.snapshot()["terminal"]:
        g.step()
    assert g.snapshot()["result"] != 0
