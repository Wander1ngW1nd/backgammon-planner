"""Regression cases for the MCTS planner, OpenSpiel evaluation, and bear-off."""

import json
from pathlib import Path
import random
import unittest

import pyspiel

from mcts.backgammon_evaluation import evaluate_openspiel
from mcts.bearoff import (
    _action_win_probabilities,
    _after_roll,
    _home_checkers,
    _turn_ends,
    _win_before_roll,
    solve_openspiel_bearoff,
)
from mcts.contact_evaluation import evaluate_openspiel_contact
from mcts import MCTSPlanner
from mcts.mcts_planner import make_openspiel_mcts

_GAME = pyspiel.load_game("backgammon(scoring_type=winloss_scoring)")
_BEAROFF_POSITIONS = Path(__file__).resolve().parents[1] / "experiments" / "bearoff_positions.json"


class ToyState:
    """A small tree with player or chance nodes and numeric terminal payoffs."""

    def __init__(self, tree, node="root"):
        self.tree = tree
        self.node = node

    def clone(self):
        return ToyState(self.tree, self.node)

    def is_terminal(self):
        return isinstance(self.node, (float, int))

    def current_player(self):
        return -2 if self.is_terminal() else self.tree[self.node][0]

    def is_chance_node(self):
        return self.current_player() == -1

    def legal_actions(self):
        return list(self.tree[self.node][1])

    def chance_outcomes(self):
        return self.tree[self.node][2]

    def apply_action(self, action):
        self.node = self.tree[self.node][1][action]

    def returns(self):
        return [self.node, -self.node]


class MCTSRegressionTests(unittest.TestCase):
    def test_selects_for_the_actual_player(self):
        for player, expected in ((1, 0), (0, 1)):
            with self.subTest(player=player):
                state = ToyState({
                    "root": (0, {0: 0, 1: "reply"}),
                    "reply": (player, {0: -1, 1: 1}),
                })
                self.assertEqual(MCTSPlanner(500, seed=5).step(state), expected)
                self.assertEqual(state.node, "root")

    def test_nonuniform_chance_and_win_loss_scoring(self):
        for p_win, expected in ((0.8, 1), (0.4, 0)):
            with self.subTest(p_win=p_win):
                state = ToyState({
                    "root": (0, {0: 0, 1: "roll"}),
                    "roll": (-1, {2: 3, 4: -1}, [(2, p_win), (4, 1 - p_win)]),
                })
                self.assertEqual(MCTSPlanner(3000, seed=9).step(state), expected)

    def test_rejects_invalid_input(self):
        planner = MCTSPlanner()
        for state in (_GAME.new_initial_state(), ToyState({}, 1)):
            with self.assertRaises(ValueError):
                planner.step(state)
            with self.assertRaises(ValueError):
                planner.choose_turn(state)

        opening = _GAME.new_initial_state().child(2)
        with self.assertRaises(ValueError):
            MCTSPlanner(exact_solver=lambda _: -1).step(opening)
        for kwargs in ({"exploration": -1}, {"exploration": float("nan")}, {"simulations": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MCTSPlanner(**kwargs)

    def test_public_factory_matches_benchmarked_configuration(self):
        state = _GAME.new_initial_state().child(2)
        expected = MCTSPlanner(
            simulations=200, seed=42, leaf_evaluator=evaluate_openspiel_contact,
            exact_solver=solve_openspiel_bearoff,
        )
        self.assertEqual(make_openspiel_mcts(seed=42).step(state), expected.step(state))
        baseline = MCTSPlanner(
            simulations=200, seed=42, leaf_evaluator=evaluate_openspiel,
            exact_solver=solve_openspiel_bearoff,
        )
        self.assertEqual(make_openspiel_mcts("heuristic", 42).step(state), baseline.step(state))
        with self.assertRaises(ValueError):
            make_openspiel_mcts("unknown")

    def test_choose_turn_completes_double_without_mutating_input(self):
        opening = _GAME.new_initial_state().child(2)
        before_roll = opening.child(opening.legal_actions()[0])
        state = before_roll.child(35)
        self.assertEqual(state.observation_tensor(state.current_player())[-2:], [6, 6])

        for variant in ("heuristic", "contact-model"):
            with self.subTest(variant=variant):
                before = state.serialize()
                actions = make_openspiel_mcts(variant, 13).choose_turn(state)
                self.assertEqual(len(actions), 2)
                self.assertEqual(state.serialize(), before)

                position = state.clone()
                planner = make_openspiel_mcts(variant, 13)
                for action in actions:
                    self.assertEqual(planner.step(position), action)
                    self.assertIn(action, position.legal_actions())
                    position.apply_action(action)
                self.assertTrue(position.is_chance_node())

    def test_forced_pass_and_symmetric_scores(self):
        rng = random.Random(8)
        passed = 0
        for _ in range(10):
            state = _GAME.new_initial_state()
            while not state.is_terminal():
                for evaluate in (evaluate_openspiel, evaluate_openspiel_contact):
                    score = evaluate(state, 0)
                    self.assertEqual(score, -evaluate(state, 1))
                    self.assertLessEqual(abs(score), 1)
                actions = state.legal_actions()
                action = rng.choice(actions)
                if not state.is_chance_node() and len(actions) == 1:
                    if "pass" in state.action_to_string(action).lower():
                        passed += 1
                        self.assertEqual(make_openspiel_mcts(seed=1).step(state), action)
                state.apply_action(action)
        self.assertGreater(passed, 0)

    def test_exact_bearoff_against_open_spiel(self):
        one = (1, 0, 0, 0, 0, 0)
        self.assertEqual(_win_before_roll(one, one), 1.0)
        self.assertAlmostEqual(_win_before_roll((0, 0, 0, 0, 0, 2), one), 4 / 36)
        self.assertAlmostEqual(_win_before_roll((3, 0, 0, 0, 0, 0), one), 6 / 36)
        self.assertIsNone(solve_openspiel_bearoff(_GAME.new_initial_state().child(2)))

        positions = json.loads(_BEAROFF_POSITIONS.read_text())["positions"]
        for fixture in positions:
            state = _GAME.deserialize_state(fixture["serial_state"])
            exact = {int(action): value for action, value in fixture["values"].items()}
            self.assertEqual(_action_win_probabilities(state), exact)
            capped_game = pyspiel.load_game("backgammon", {"max_player_turns": state.move_number()})
            self.assertIsNone(solve_openspiel_bearoff(capped_game.deserialize_state(fixture["serial_state"])))

            before_roll = _GAME.new_initial_state()
            for action in state.history()[:-fixture["decision"]]:
                before_roll.apply_action(action)
            self.assertTrue(before_roll.is_chance_node())
            player = state.current_player()
            home = _home_checkers(before_roll, player)
            rolls = set()
            for action, _ in before_roll.chance_outcomes():
                rolled = before_roll.child(action)
                dice = tuple(map(int, rolled.observation_tensor(player)[-2:]))
                if dice in rolls:
                    continue
                rolls.add(dice)
                successors = {_home_checkers(turn, player) for turn in _turn_ends(rolled, player)}
                self.assertEqual(_after_roll(home, *dice), successors)
            self.assertEqual(len(rolls), 21)
