"""Run the MCTS configurations against a fixed greedy opponent in OpenSpiel."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import platform
import random
import subprocess
from time import process_time_ns

import numpy as np
import pyspiel

from mcts.backgammon_evaluation import evaluate_openspiel
from mcts.bearoff import solve_openspiel_bearoff
from mcts.contact_evaluation import _MODEL_WEIGHT, evaluate_openspiel_contact
from expectimax_backend.openspiel_bot import OpenSpielBot
from expectimax_backend.planner_api import Planner
from mcts.experiments.match_report import load_report, recorded_pairs, save_report
from mcts.mcts_planner import make_openspiel_mcts as make_planner

GAME = pyspiel.load_game("backgammon(scoring_type=winloss_scoring)")
_SERIES = {
    "demo": (42, 1),
    "G0": (319696903, 32),
    "G1": (730042159, 64),
    "G2": (1894237511, 64),
    "G3": (2026121501, 128),
}
_EVALUATION_VARIANTS = ("heuristic", "contact-model")
_SEARCH_VARIANTS = ("greedy-contact-exact", "contact-model")
_MATCH_FILES = (
    "mcts/mcts.py", "mcts/mcts_planner.py", "mcts/backgammon_evaluation.py",
    "mcts/contact_evaluation.py", "mcts/bearoff.py", "mcts/experiments/compare_mcts.py",
    "mcts/experiments/match_report.py", "mcts/uv.lock",
    "expectimax_backend/openspiel_bot.py", "expectimax_backend/planner_api.py",
)


def _run_metadata(variants: tuple[str, str], series: list[str], workers: int) -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        git = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
            capture_output=True, text=True, check=False,
        )
        commit = git.stdout.strip() if git.returncode == 0 else None
    except FileNotFoundError:
        commit = None

    configurations = {}
    for variant in variants:
        if variant == "greedy-contact-exact":
            configurations[variant] = {"search": "one-action greedy", "leaf": "contact blend"}
        else:
            planner = make_planner(variant, 0)
            configurations[variant] = {
                "search": "MCTS with UCT", "simulations_per_decision": planner.simulations,
                "exploration": planner.exploration,
                "leaf": "heuristic" if variant == "heuristic" else "contact blend",
            }
        configurations[variant]["exact_bearoff"] = True

    return {
        "format_version": 1,
        "git_commit": commit,
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in _MATCH_FILES},
        "contact_weights_sha256": hashlib.sha256((root / "mcts/contact_weights.npz").read_bytes()).hexdigest(),
        "contact_model_weight": _MODEL_WEIGHT,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "open_spiel": version("open-spiel"),
        "numpy": np.__version__,
        "openblas_threads": os.getenv("OPENBLAS_NUM_THREADS"),
        "workers": workers,
        "timing": "Planner process CPU nanoseconds per non-forced decision",
        "game": {"name": GAME.get_type().short_name, **GAME.get_parameters()},
        "opponent": {"search": "one-action greedy", "leaf": "heuristic", "exact_bearoff": False},
        "variants": configurations,
        "series": {name: {"generator_seed": _SERIES[name][0], "pairs": _SERIES[name][1]} for name in series},
    }


class RichGreedy:
    """Choose one immediate successor with the original or learned evaluation."""

    def __init__(self, seed: int, *, contact_model: bool = False) -> None:
        self._random = random.Random(seed)
        self._contact_model = contact_model
        self._evaluate = evaluate_openspiel_contact if contact_model else evaluate_openspiel

    def step(self, state: pyspiel.State) -> int:
        actions = state.legal_actions()
        if len(actions) == 1:
            return actions[0]
        if self._contact_model:
            solved = solve_openspiel_bearoff(state)
            if solved is not None:
                return solved

        player = state.current_player()
        self._random.shuffle(actions)

        def score(action: int) -> float:
            child = state.child(action)
            if child.is_terminal():
                return child.returns()[player]
            return self._evaluate(child, player)

        return max(actions, key=score)


class CheckedPlanner:
    def __init__(self, planner: Planner, *, measure_time: bool = False) -> None:
        self._planner = planner
        self._measure_time = measure_time
        self.actions = 0
        self.nonforced_cpu_ns: list[int] = []

    def step(self, state: pyspiel.State) -> int:
        before = state.serialize()
        legal = state.legal_actions()
        started = process_time_ns() if self._measure_time and len(legal) > 1 else None
        action = self._planner.step(state)
        if started is not None:
            self.nonforced_cpu_ns.append(process_time_ns() - started)
        if action not in legal or state.serialize() != before:
            raise ValueError(f"{type(self._planner).__name__} returned an illegal move or changed the state")
        self.actions += 1
        return action


def _play_pair(task: tuple[str, int, int, int]) -> dict:
    variant, dice_seed, planner_seed, opponent_seed = task
    games = []
    for seat in range(2):
        if variant == "greedy-contact-exact":
            planner = RichGreedy(planner_seed, contact_model=True)
        else:
            planner = make_planner(variant, planner_seed)
        tested = CheckedPlanner(planner, measure_time=True)
        player = OpenSpielBot(tested)
        opponent = OpenSpielBot(RichGreedy(opponent_seed))
        bots = [player, opponent] if seat == 0 else [opponent, player]
        utility = pyspiel.evaluate_bots(GAME.new_initial_state(), bots, dice_seed)
        games.append({
            "seat": seat, "result": int(utility[seat]), "actions": tested.actions,
            "nonforced_cpu_ns": tested.nonforced_cpu_ns,
        })
    return {
        "variant": variant,
        "rolls": dice_seed,
        "ours_seed": planner_seed,
        "opponent_seed": opponent_seed,
        "games": games,
    }


def _play_both_variants(
    variants: tuple[str, str], seeds: tuple[int, int, int]
) -> tuple[dict, dict]:
    return _play_pair((variants[0], *seeds)), _play_pair((variants[1], *seeds))


def _run_series(
    series: str, variants: tuple[str, str], pool: ProcessPoolExecutor,
    report: dict, output: Path | None,
) -> list[dict]:
    seed, pair_count = _SERIES[series]
    rng = random.Random(seed)
    seeds = [tuple(rng.randrange(1, 2**31 - 1) for _ in range(3)) for _ in range(pair_count)]
    completed = recorded_pairs(report.get(series, []), seeds, variants)
    pending = {
        pool.submit(_play_both_variants, variants, triplet): triplet[0]
        for triplet in seeds if triplet[0] not in completed
    }
    print(f"Running {series} with {len(pending)}/{pair_count} dice pairs pending", flush=True)

    try:
        for future in as_completed(pending):
            completed[pending[future]] = future.result()
            report[series] = [row for dice, _, _ in seeds for row in completed.get(dice, ())]
            if output is not None:
                save_report(output, report)
    except KeyboardInterrupt:
        pool.shutdown(cancel_futures=True)
        raise
    return report[series]


def _summarize(label: str, rows: list[dict], variants: tuple[str, str]) -> None:
    print(label)
    for variant in variants:
        results = [game["result"] for row in rows if row["variant"] == variant for game in row["games"]]
        wins, draws = results.count(1), results.count(0)
        print(f"  {variant}  {wins}/{len(results)} wins, {draws} draws")

    # The tasks interleave the two variants on each dice seed, in generator order.
    pair_differences = []
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        if first["rolls"] != second["rolls"]:
            raise ValueError("Both configurations must use the same dice seed within each pair.")
        first_wins = sum(game["result"] == 1 for game in first["games"])
        second_wins = sum(game["result"] == 1 for game in second["games"])
        pair_differences.append((second_wins - first_wins) / 2)
    if len(pair_differences) > 1:
        delta = np.asarray(pair_differences)
        rng = np.random.default_rng(20261215)
        samples = rng.integers(len(delta), size=(10_000, len(delta)))
        low, high = 100 * np.quantile(delta[samples].mean(axis=1), [0.025, 0.975])
        print(
            f"  Win-rate difference ({variants[1]} minus {variants[0]}) "
            f"{100 * delta.mean():+.2f} pp (paired 95% CI {low:+.2f} to {high:+.2f})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", choices=_SERIES, nargs="+", default=["demo"])
    parser.add_argument(
        "--compare-search", action="store_true",
        help="Compare greedy and MCTS using the same evaluator and exact bear-off solver",
    )
    parser.add_argument("--workers", type=int, default=4, help="Number of match worker processes")
    parser.add_argument("--output", type=Path, help="Write an atomic JSON checkpoint after each dice pair")
    parser.add_argument("--resume", action="store_true", help="Continue the run saved at --output")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.resume and args.output is None:
        parser.error("--resume requires --output")

    variants = _SEARCH_VARIANTS if args.compare_search else _EVALUATION_VARIANTS
    series_names = list(dict.fromkeys(args.series))
    report = {}
    if args.output is not None:
        metadata = _run_metadata(variants, series_names, args.workers)
        try:
            report = load_report(args.output, metadata, resume=args.resume)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for series in series_names:
                rows = _run_series(series, variants, pool, report, args.output)
                _summarize(series, rows, variants)
    except KeyboardInterrupt:
        parser.exit(130, "Match run interrupted. Use --resume to continue a saved run.\n")

    if "G1" in report and "G2" in report:
        _summarize("G1 + G2", report["G1"] + report["G2"], variants)


if __name__ == "__main__":
    main()
