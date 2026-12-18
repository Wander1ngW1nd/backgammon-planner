"""Mirrored games with per-turn time or evaluation budgets.

Run python evaluate.py --quick for a four-game check of the heuristic
Expectimax agent and Hybrid MCTS. Full studies include the neural agent and require the C++ build.
Historical match groups and reproduction instructions are in EVAL.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
from importlib.metadata import version
import json
import math
import random
import sys
import tempfile
import time
from functools import lru_cache
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backgammon-backend"))

from bgbackend import make_agent  # noqa: E402
from bgbackend.agents import AGENTS  # noqa: E402
from bgbackend.engine import clear_cache, is_terminal, legal_moves, result, sample_roll, start_game  # noqa: E402

MAX_PLIES = 1000
TIME_BUDGETS = (0.1, 0.5, 1.0)
EVAL_BUDGETS = (500, 2000, 10000)
SEARCH_AGENTS = {"expectimax", "mcts"}
LADDER = (
    "os_mcts:simulations=50",
    "os_mcts:simulations=200",
    "os_mcts:simulations=1000",
)


def load_modules(modules: tuple[str, ...]) -> None:
    import adapters  # noqa: F401  — expectimax, os_mcts, Danil's budgeted mcts
    for module in modules:
        importlib.import_module(module)


def _base(spec: str) -> str:
    return spec.partition(":")[0]


def apply_budget(spec: str, time_limit: float | None = None, max_evals: int | None = None) -> str:
    """Attach a budget only to expectimax and the teammate MCTS."""
    if _base(spec) not in SEARCH_AGENTS:
        return spec
    extras = []
    if time_limit is not None:
        extras.append(f"time_limit={time_limit}")
    if max_evals is not None:
        extras.append(f"max_evals={int(max_evals)}")
    if not extras:
        return spec
    args = spec.partition(":")[2]
    parts = [part for part in (args, *extras) if part]
    return f"{_base(spec)}:{','.join(parts)}"


def ablation_opponent(time_limit: float | None = None, max_evals: int | None = None) -> tuple[str, str]:
    """Return ``(spec, note)``. The note is empty when the teammate agent is registered."""
    if "mcts" in AGENTS:
        return apply_budget("mcts", time_limit, max_evals), ""
    if max_evals is not None:
        cap = int(max_evals)
        return (
            f"os_mcts:simulations={cap},max_evals={cap}",
            "teammate mcts is not registered; OpenSpiel MCTS is the stand-in",
        )
    return (
        f"os_mcts:simulations=100000,time_limit={time_limit}",
        "teammate mcts is not registered; OpenSpiel MCTS is the stand-in",
    )


def roster() -> list[str]:
    names = [
        "random",
        "greedy",
        "expectimax:leaf=heuristic",
        "expectimax:leaf=network",
        *LADDER,
    ]
    if "mcts" in AGENTS:
        names.append("mcts")
    return names


class _Meter:
    def __init__(self, agent):
        self.agent = agent
        self.times: list[float] = []
        self.evals: list[int] = []

    def reset(self) -> None:
        self.times.clear()
        self.evals.clear()
        self.agent.reset()

    def choose(self, state, roll):
        started = time.perf_counter()
        move = self.agent.choose(state, roll)
        self.times.append(time.perf_counter() - started)
        self.evals.append(int(getattr(self.agent, "last_eval_calls", 0)))
        return move

    @property
    def name(self) -> str:
        return self.agent.name

    @property
    def rng(self):
        return self.agent.rng


def prepare(spec: str) -> _Meter:
    agent = make_agent(spec)
    agent.last_eval_calls = 0
    if _base(spec) == "random":
        original = agent.choose

        def choose(state, roll, original=original, agent=agent):
            agent.last_eval_calls = 0
            return original(state, roll)

        agent.choose = choose
    elif _base(spec) == "greedy":
        original = agent.choose

        def choose(state, roll, original=original, agent=agent):
            agent.last_eval_calls = len(legal_moves(state, roll))
            return original(state, roll)

        agent.choose = choose
    return _Meter(agent)


def play_game(agent0: _Meter, agent1: _Meter, seed: int) -> dict:
    rng = random.Random(seed)
    for agent in (agent0, agent1):
        agent.reset()
        agent.rng.seed(seed * 2 + (1 if agent is agent0 else 2))
    clear_cache()
    state = start_game(rng)
    plies = 0
    while not is_terminal(state) and plies < MAX_PLIES:
        roll = sample_roll(state, rng)
        options = legal_moves(state, roll)
        player = state.turn
        if len(options) == 1:
            choice = options[0]
        else:
            choice = (agent0, agent1)[player].choose(state, roll)
            if choice not in options:
                who = (agent0, agent1)[player].name
                raise RuntimeError(f"{who} returned a position that is not a legal move for {roll}")
        state = choice
        plies += 1
    return {
        "points": result(state),
        "plies": plies,
        "unfinished": plies >= MAX_PLIES and result(state) == 0,
        "time0": tuple(agent0.times),
        "time1": tuple(agent1.times),
        "evals0": tuple(agent0.evals),
        "evals1": tuple(agent1.evals),
    }


def _worker(task: dict) -> dict:
    load_modules(tuple(task["modules"]))
    spec_a, spec_b = task["spec_a"], task["spec_b"]
    agent_a, agent_b = prepare(spec_a), prepare(spec_b)
    if task["a_first"]:
        played = play_game(agent_a, agent_b, task["seed"])
        points_a = played["points"]
        time_a, time_b = played["time0"], played["time1"]
        evals_a, evals_b = played["evals0"], played["evals1"]
    else:
        played = play_game(agent_b, agent_a, task["seed"])
        points_a = -played["points"]
        time_a, time_b = played["time1"], played["time0"]
        evals_a, evals_b = played["evals1"], played["evals0"]
    return {
        "spec_a": spec_a,
        "spec_b": spec_b,
        "seed": task["seed"],
        "a_first": task["a_first"],
        "points_a": points_a,
        "plies": played["plies"],
        "unfinished": played["unfinished"],
        "time_a": time_a,
        "time_b": time_b,
        "evals_a": evals_a,
        "evals_b": evals_b,
        "count_in": list(task["count_in"]),
        "budget": task["budget"],
        "budget_kind": task["budget_kind"],
    }


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, tuple[float, float]]:
    if n == 0:
        nan = float("nan")
        return nan, (nan, nan)
    p = wins / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, (centre - half, centre + half)


def mean_ci(values: list[float], z: float = 1.96) -> tuple[float, tuple[float, float]]:
    n = len(values)
    if n == 0:
        nan = float("nan")
        return nan, (nan, nan)
    mean = sum(values) / n
    if n == 1:
        return mean, (mean, mean)
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    half = z * math.sqrt(variance / n)
    return mean, (mean - half, mean + half)


def _flat_stats(groups: list[tuple]) -> dict[str, float]:
    times = [sample for group in groups for sample in group]
    if not times:
        return {"avg": 0.0, "max": 0.0, "n": 0}
    return {"avg": sum(times) / len(times), "max": max(times), "n": len(times)}


def summarize_match(rows: list[dict]) -> dict:
    finished = [row for row in rows if row["points_a"] != 0]
    wins = sum(row["points_a"] > 0 for row in finished)
    rate, rate_ci = wilson(wins, len(finished))
    ppg, ppg_ci = mean_ci([row["points_a"] for row in rows])
    time_a = _flat_stats([row["time_a"] for row in rows])
    time_b = _flat_stats([row["time_b"] for row in rows])
    evals_a = _flat_stats([row["evals_a"] for row in rows])
    evals_b = _flat_stats([row["evals_b"] for row in rows])
    return {
        "a": rows[0]["spec_a"],
        "b": rows[0]["spec_b"],
        "budget": rows[0]["budget"],
        "budget_kind": rows[0]["budget_kind"],
        "games": len(rows),
        "unfinished": sum(bool(row["unfinished"]) for row in rows),
        "wins_a": wins,
        "win_rate_a": rate,
        "win_rate_ci": list(rate_ci),
        "ppg_a": ppg,
        "ppg_ci": list(ppg_ci),
        "avg_time_per_move_a": time_a["avg"],
        "max_time_per_move_a": time_a["max"],
        "avg_eval_calls_per_move_a": evals_a["avg"],
        "avg_time_per_move_b": time_b["avg"],
        "max_time_per_move_b": time_b["max"],
        "avg_eval_calls_per_move_b": evals_b["avg"],
        "moves_a": time_a["n"],
        "moves_b": time_b["n"],
    }


def elo_ratings(rows: list[dict], k: float = 32.0) -> dict[str, float]:
    ratings = {}
    for row in rows:
        for spec in (row["spec_a"], row["spec_b"]):
            ratings.setdefault(spec, 1500.0)
        if row["unfinished"] or row["points_a"] == 0:
            score = 0.5
        else:
            score = 1.0 if row["points_a"] > 0 else 0.0
        left, right = ratings[row["spec_a"]], ratings[row["spec_b"]]
        expected = 1.0 / (1.0 + 10 ** ((right - left) / 400.0))
        ratings[row["spec_a"]] = left + k * (score - expected)
        ratings[row["spec_b"]] = right + k * ((1.0 - score) - (1.0 - expected))
    return ratings


def _task(spec_a, spec_b, seed, a_first, modules, count_in, budget, budget_kind) -> dict:
    return {
        "spec_a": spec_a,
        "spec_b": spec_b,
        "seed": seed,
        "a_first": a_first,
        "modules": list(modules),
        "count_in": list(count_in),
        "budget": budget,
        "budget_kind": budget_kind,
    }


def _mirrored(spec_a, spec_b, n_games, seed, modules, count_in, budget, budget_kind) -> list[dict]:
    pairs = (n_games + 1) // 2
    tasks = []
    for index in range(pairs):
        for first in (True, False):
            tasks.append(_task(
                spec_a, spec_b, seed + index, first, modules, count_in, budget, budget_kind,
            ))
    return tasks


def quick_tasks(seed: int, modules: tuple[str, ...]) -> list[dict]:
    """Four games covering both budget modes with the heuristic Expectimax agent."""
    time_opponent, _note = ablation_opponent(time_limit=0.2)
    eval_opponent, _note = ablation_opponent(max_evals=50)
    expectimax_time = apply_budget("expectimax", time_limit=0.2)
    expectimax_evals = apply_budget("expectimax", max_evals=50)
    return [
        _task("random", "greedy", seed, True, modules, ["round_robin"], None, None),
        _task("greedy", expectimax_time, seed + 1, True, modules, ["round_robin"], 0.2, "time"),
        _task(expectimax_time, time_opponent, seed + 2, True, modules,
              ["round_robin", "ablation_time"], 0.2, "time"),
        _task(expectimax_evals, eval_opponent, seed + 3, True, modules,
              ["round_robin", "ablation_compute"], 50, "compute"),
    ]


def study_tasks(args, modules: tuple[str, ...]) -> list[dict]:
    tasks = []
    modes = ("time", "compute") if args.mode == "both" else (args.mode,)
    for mode in modes:
        if mode == "time":
            # 1.0s search-vs-search games take about a minute, so the matrix
            # uses a shared 0.1s clock. The 0.5s and 1.0s points are the
            # ablation series below.
            fielded = [apply_budget(spec, time_limit=0.1) for spec in roster()]
            kind, default_budget = "time", 0.1
        else:
            fielded = [apply_budget(spec, max_evals=2000) for spec in roster()]
            kind, default_budget = "compute", 2000
        for index, (left, right) in enumerate(combinations(fielded, 2)):
            tasks.extend(_mirrored(
                left, right, args.games, args.seed + 10007 * index,
                modules, ["round_robin"], default_budget, kind,
            ))
        budgets = TIME_BUDGETS if mode == "time" else EVAL_BUDGETS
        series = "ablation_time" if mode == "time" else "ablation_compute"
        for leaf in ("heuristic", "network"):
            for offset, budget in enumerate(budgets):
                spec = f"expectimax:leaf={leaf}"
                if mode == "time":
                    left = apply_budget(spec, time_limit=budget)
                    right, _note = ablation_opponent(time_limit=budget)
                else:
                    left = apply_budget(spec, max_evals=budget)
                    right, _note = ablation_opponent(max_evals=budget)
                tasks.extend(_mirrored(
                    left, right, args.games, args.seed + 50000 + 1000 * offset,
                    modules, [series], budget, mode,
                ))
    return tasks


def _jsonable(row: dict) -> dict:
    out = dict(row)
    for key in ("time_a", "time_b", "evals_a", "evals_b"):
        out[key] = list(out[key])
    return out


def _match_groups(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list] = {}
    order: list[tuple] = []
    for row in rows:
        for series in row["count_in"]:
            key = (series, row["spec_a"], row["spec_b"], row["budget_kind"], row["budget"])
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(row)
    matches = []
    for key in order:
        summary = summarize_match(groups[key])
        summary["series"] = key[0]
        matches.append(summary)
    return matches


def write_reports(payload: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.json"
    games_path = output / "games.csv"
    summary_path = output / "summary.csv"
    latest.write_text(json.dumps(payload, indent=2))
    game_fields = [
        "series", "budget_kind", "budget", "spec_a", "spec_b", "seed", "a_first",
        "points_a", "plies", "unfinished", "moves_a", "moves_b",
        "time_a", "time_b", "max_time_a", "max_time_b", "evals_a", "evals_b",
    ]
    with games_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=game_fields)
        writer.writeheader()
        for row in payload["games"]:
            writer.writerow({
                "series": "|".join(row["count_in"]),
                "budget_kind": row["budget_kind"],
                "budget": row["budget"],
                "spec_a": row["spec_a"],
                "spec_b": row["spec_b"],
                "seed": row["seed"],
                "a_first": row["a_first"],
                "points_a": row["points_a"],
                "plies": row["plies"],
                "unfinished": row["unfinished"],
                "moves_a": len(row["time_a"]),
                "moves_b": len(row["time_b"]),
                "time_a": sum(row["time_a"]),
                "time_b": sum(row["time_b"]),
                "max_time_a": max(row["time_a"], default=0),
                "max_time_b": max(row["time_b"], default=0),
                "evals_a": sum(row["evals_a"]),
                "evals_b": sum(row["evals_b"]),
            })
    if payload["matches"]:
        fields = list(payload["matches"][0].keys())
        with summary_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(payload["matches"])


def _print_match(match: dict) -> None:
    rate = match["win_rate_a"]
    lo, hi = match["win_rate_ci"]
    print(
        f"  {match['series']}: {match['a']} vs {match['b']}  "
        f"win {rate:.3f} [{lo:.3f}, {hi:.3f}]  ppg {match['ppg_a']:+.3f}  "
        f"time {match['avg_time_per_move_a']:.4f}/{match['avg_time_per_move_b']:.4f}s  "
        f"evals {match['avg_eval_calls_per_move_a']:.1f}/{match['avg_eval_calls_per_move_b']:.1f}"
    )


@lru_cache(maxsize=1)
def _checkpoint_hash() -> str:
    return hashlib.sha256((ROOT / "expectimax_backend/model.pt").read_bytes()).hexdigest()


def _configuration(args, workers: int, note: str) -> dict:
    from adapters.expectimax_agent import _CPP_DEPTHS

    return {
        "quick": bool(args.quick),
        "seed": args.seed,
        "double_budget": "half reserved for the second decision",
        "clock_fraction": 0.95,
        "mode": "quick" if args.quick else args.mode,
        "games_requested": 4 if args.quick else args.games,
        "workers": workers,
        "ablation_note": note,
        "mcts_registered": "mcts" in AGENTS,
        "python": sys.version.split()[0],
        "open_spiel": version("open-spiel"),
        "numpy": version("numpy"),
        "torch": None if args.quick else version("torch"),
        "network_checkpoint": None if args.quick else "expectimax_backend/model.pt",
        "checkpoint_sha256": None if args.quick else _checkpoint_hash(),
        "cpp_expectimax_depths": [] if args.quick else list(_CPP_DEPTHS),
        "python_search": "star2",
        "mcts_leaf": "contact-model" if not args.mcts_module else None,
        "extra_modules": args.mcts_module,
    }



def _payload(rows: list[dict], args, workers: int, note: str) -> dict:
    matches = _match_groups(rows) if rows else []
    robin = [row for row in rows if "round_robin" in row["count_in"]]
    return {
        **_configuration(args, workers, note),
        "matches": matches,
        "elo": elo_ratings(robin) if robin else {},
        "games": [_jsonable(row) for row in rows],
    }


def run(args) -> dict:
    modules = tuple(args.mcts_module) or ("adapters.mcts_template",)
    load_modules(modules)

    if args.mode in ("time", "both") and args.workers != 1 and not args.quick:
        raise SystemExit("Time mode needs --workers 1 so the clock is not shared across processes.")
    tasks = quick_tasks(args.seed, modules) if args.quick else study_tasks(args, modules)
    note = ablation_opponent()[1]
    if not args.quick:
        probe = make_agent("expectimax:leaf=network,max_evals=1")
        print(f"Network checkpoint: {probe.leaf_source} (C++ depth 0..1 only)", flush=True)
        mcts_probe = make_agent("mcts:max_evals=1")
        print(f"MCTS leaf: {mcts_probe.leaf_source}", flush=True)
    else:
        print("Expectimax leaf: heuristic", flush=True)
    if note:
        print(note, flush=True)
    workers = 1 if args.quick else args.workers
    if args.output is None:
        runs = ROOT / "runs"
        runs.mkdir(exist_ok=True)
        args.output = Path(tempfile.mkdtemp(prefix="tournament-", dir=runs))
    else:
        if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
            raise SystemExit("Choose an empty --output directory to preserve previous results.")
        args.output.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {args.output.resolve()}", flush=True)
    journal_path = args.output / ("quick.jsonl" if args.quick else f"{args.mode}.jsonl")
    started = time.perf_counter()
    rows: list[dict] = []

    def accept(row: dict, index: int) -> None:
        rows.append(row)
        with journal_path.open("a") as journal:
            journal.write(json.dumps(_jsonable(row)) + "\n")
        print(
            f"  game {index}/{len(tasks)}  {row['spec_a']} vs {row['spec_b']}  "
            f"points {row['points_a']:+d}  {time.perf_counter() - started:.0f}s",
            flush=True,
        )
        if index == len(tasks) or index % 50 == 0:
            partial = _payload(rows, args, workers, note)
            partial["games_done"] = index
            stem = "quick" if args.quick else args.mode
            (args.output / f"{stem}.partial.json").write_text(json.dumps(
                {key: value for key, value in partial.items() if key != "games"}
            ))

    # Record the plan before the first move, even if the run is interrupted.
    config = _configuration(args, workers, note)
    config["tasks"] = tasks
    with (args.output / "config.json").open("x") as handle:
        json.dump(config, handle, indent=2)
    journal_path.touch(exist_ok=False)
    print(f"Playing {len(tasks)} game(s), workers={workers}", flush=True)
    if workers > 1:
        with Pool(workers) as pool:
            for index, row in enumerate(pool.imap_unordered(_worker, tasks, chunksize=1), 1):
                accept(row, index)
    else:
        for index, task in enumerate(tasks, 1):
            accept(_worker(task), index)
    payload = _payload(rows, args, workers, note)
    write_reports(payload, args.output)
    print(f"Finished in {time.perf_counter() - started:.1f}s", flush=True)
    for match in payload["matches"]:
        _print_match(match)
    print("Elo:", ", ".join(f"{name} {rating:.0f}" for name, rating in
                             sorted(payload["elo"].items(), key=lambda item: -item[1])))
    return payload


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate backgammon planning agents")
    parser.add_argument("--games", type=int, default=500, help="Mirrored games per pair (study default 500)")
    parser.add_argument("--workers", type=int, default=1, help="Processes. Time mode must stay at 1")
    parser.add_argument("--mode", choices=("time", "compute", "both"), default="time")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mcts-module", action="append", default=[],
                        help="Module that registers the teammate agent 'mcts'. Repeatable.")
    parser.add_argument("--quick", action="store_true", help="Four-game wiring check. Does not start the study.")
    parser.add_argument("--output", type=Path, help="Empty directory (default: a new directory in runs/)")
    args = parser.parse_args(argv)
    if not args.quick and (args.games < 2 or args.games % 2):
        raise SystemExit("--games must be positive and even for complete mirrored pairs")
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    run(args)


if __name__ == "__main__":
    main()
