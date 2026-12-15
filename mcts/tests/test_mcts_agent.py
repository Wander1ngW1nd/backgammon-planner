"""Integration checks with the optional shared bgbackend package."""

import random
import unittest

try:
    from bgbackend import legal_moves, start_game
    from bgbackend.tournament import play_match
except ModuleNotFoundError as error:
    if error.name != "bgbackend":
        raise
    raise unittest.SkipTest("The optional bgbackend package is not on PYTHONPATH") from error

from mcts.mcts_agent import MCTSAgent


class SharedBackendMCTSTests(unittest.TestCase):
    def assert_canonical_move(self, state, roll):
        before = state._ps.serialize()
        options = legal_moves(state, roll)
        self.assertGreater(len(options), 1)
        chosen = MCTSAgent(seed=42).choose(state, roll)
        self.assertTrue(any(chosen is option for option in options))
        self.assertEqual(state._ps.serialize(), before)
        self.assertEqual(chosen.turn, 1 - state.turn)
        return chosen

    def test_opening_for_both_players(self):
        for player in (0, 1):
            with self.subTest(player=player):
                state = start_game(random.Random(0), first_player=player)
                self.assert_canonical_move(state, (3, 1))

    def test_double_returns_a_full_turn(self):
        opening = start_game(random.Random(0), first_player=0)
        state = legal_moves(opening, (3, 1))[0]
        after_double = self.assert_canonical_move(state, (6, 6))
        self.assertTrue(after_double._ps.is_chance_node())

    def test_shared_runner_plays_both_seats(self):
        games = play_match("mcts", "greedy", n_games=2, seed=42, modules=("mcts.mcts_agent",))
        self.assertEqual({game["seed"] for game in games}, {42})
        self.assertEqual([game["a_is_player0"] for game in games], [True, False])
        self.assertTrue(all(game["points_a"] != 0 and game["moves_a"] > 0 for game in games))
