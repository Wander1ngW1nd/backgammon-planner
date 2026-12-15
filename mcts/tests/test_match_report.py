"""Regression cases for incomplete and incompatible match checkpoints."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mcts.experiments.match_report import load_report, recorded_pairs, save_report

_VARIANTS = ("heuristic", "contact-model")
_SEEDS = [(4, 5, 6), (7, 8, 9)]


def _rows(dice, planner, opponent):
    return [
        {
            "variant": variant, "rolls": dice, "ours_seed": planner, "opponent_seed": opponent,
            "games": [{"seat": 0, "result": 1}, {"seat": 1, "result": 0}],
        }
        for variant in _VARIANTS
    ]


class MatchReportTests(unittest.TestCase):
    def test_partial_checkpoint_can_be_resumed(self):
        metadata = {"format_version": 1}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "matches.json"
            report = load_report(path, metadata, resume=False)
            report["G1"] = _rows(*_SEEDS[1])
            save_report(path, report)

            restored = load_report(path, metadata, resume=True)
            self.assertEqual(restored, report)
            completed = recorded_pairs(restored["G1"], _SEEDS, _VARIANTS)
            self.assertEqual(completed, {7: tuple(report["G1"])})
            with self.assertRaisesRegex(ValueError, "already exists"):
                load_report(path, metadata, resume=False)
            with self.assertRaisesRegex(ValueError, "different run configuration"):
                load_report(path, {"format_version": 2}, resume=True)

    def test_rejects_bad_pairs(self):
        rows = _rows(*_SEEDS[0])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            recorded_pairs(rows[:1], _SEEDS, _VARIANTS)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            recorded_pairs(rows + rows, _SEEDS, _VARIANTS)
        rows[1]["opponent_seed"] = 99
        with self.assertRaisesRegex(ValueError, "different settings"):
            recorded_pairs(rows, _SEEDS, _VARIANTS)
