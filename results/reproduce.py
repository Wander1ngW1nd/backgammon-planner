"""Recompute published summaries from archived choices and mirrored game logs."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate import elo_ratings, summarize_match
from position_quality.reference import read
from position_quality.report import paired_intervals, score

HERE = Path(__file__).resolve().parent
QUALITY = HERE.parent / "position_quality"


def table(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def by_id(rows):
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate position ID")
    return indexed


def decisions():
    positions = by_id(read(QUALITY / "positions.jsonl"))
    refs = by_id(read(QUALITY / "gnu2.jsonl"))
    if len(positions) != 1000 or refs.keys() != positions.keys() or any(
        ref["ply"] != 2 for ref in refs.values()
    ):
        raise ValueError("Expected 1,000 positions with two-ply references")

    groups = defaultdict(dict)
    for row in table(QUALITY / "matrix21/decisions.csv"):
        key, agent = row["id"], row["agent"]
        if key in groups[agent]:
            raise ValueError(f"Duplicate decision for {key}, {agent}")
        saved = float(row.pop("regret_pp"))
        loss = score(positions[key], refs[key], row)["regret_pp"]
        if not np.isclose(loss, saved, atol=1e-8, rtol=0):
            raise ValueError(f"Regret mismatch for {key}, {agent}")
        groups[agent][key] = dict(row, regret_pp=loss)

    means = table(QUALITY / "matrix21/means.csv")
    if len(means) != 41 or len(groups) != 41 or {row["agent"] for row in means} != groups.keys():
        raise ValueError("Expected 41 configurations")
    print("Agent  regret (pp)  CPU (ms)  wall (ms)")
    for row in means:
        agent = row["agent"]
        if groups[agent].keys() != positions.keys() or int(row["n"]) != len(positions):
            raise ValueError(f"Incomplete matrix for {agent}")
        fields = ("regret_pp", "cpu_ms", "wall_ms")
        averages = np.mean([[float(r[k]) for k in fields] for r in groups[agent].values()], axis=0)
        np.testing.assert_allclose(averages, [float(row[k]) for k in fields], err_msg=agent)
        print(agent, *(f"{x:.3f}" for x in averages))

    names = ("mcts500-net", "expect1-net", "expect2-net")
    for d in paired_intervals({k: groups[k] for k in names}, positions):
        print(f"{d['first']} minus {d['second']} (pp)  {d['delta_pp']:.3f} "
              f"[{d['low_pp']:.3f}, {d['high_pp']:.3f}]")
    return positions, groups


def phases(positions, groups):
    runs = by_id(table(QUALITY / "phase_runs.csv"))
    if runs.keys() != positions.keys():
        raise ValueError("Phase study position mismatch")
    values = defaultdict(list)
    for key, row in runs.items():
        phase = positions[key]["phase"]
        if row["phase"] != phase:
            raise ValueError(f"Phase mismatch for {key}")
        budgets = (50, 5000)
        losses = np.array([[float(row[f"n{n}_seed{s}"]) for n in budgets] for s in range(42, 50)])
        np.testing.assert_allclose(losses[0], [groups[f"mcts{n}-net"][key]["regret_pp"] for n in budgets])
        values[phase].append([float(row["reply_edges"]), *losses.mean(0), *losses.std(0, ddof=1)])

    print("Phase  width  mean50  mean5000  SD50  SD5000")
    for row in table(QUALITY / "phase_means.csv"):
        phase = row["phase"]
        if len(values[phase]) != 200:
            raise ValueError(f"Incomplete phase {phase}")
        stats = np.mean(values.pop(phase), axis=0)
        fields = ("edges", "mean50", "mean5000", "sd50", "sd5000")
        np.testing.assert_allclose(stats, [float(row[k]) for k in fields], atol=5e-6)
        print(phase, f"{stats[0]/21:.1f}", *(f"{x:.2f}" for x in stats[1:]))
    if values:
        raise ValueError("Missing phase summary")


def paired_win_interval(rows):
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["seed"]].append(row)
    for seed, pair in pairs.items():
        if len(pair) != 2 or {r["a_first"] for r in pair} != {False, True}:
            raise ValueError(f"Missing or duplicate seat for seed {seed}")
    rates = [sum(r["points_a"] > 0 for r in pair) / 2 for pair in pairs.values()]
    samples = np.random.default_rng(20261215).choice(rates, size=(10000, len(rates)))
    return np.quantile(samples.mean(axis=1), [0.025, 0.975])


def tournaments():
    series = defaultdict(list)
    rated = []
    for path, n in [("compute/compute.jsonl", 5400), ("time/time.jsonl", 720),
                    ("heuristic_mcts.jsonl", 100)]:
        rows = read(HERE / path)
        if len(rows) != n or any(r["unfinished"] or not r["points_a"] for r in rows):
            raise ValueError(f"Incomplete archive in {path}")
        for row in rows:
            name, = row["count_in"]
            series[name, row["spec_a"], row["spec_b"], row["budget_kind"], row["budget"]].append(row)
            if name == "round_robin":
                rated.append(row)

    saved = json.loads((HERE / "latest.json").read_text())
    matches = []
    print("First agent vs second  wins  paired 95% interval  points/game")
    for (name, a, b, kind, budget), rows in series.items():
        lo, hi = paired_win_interval(rows)
        match = dict(summarize_match(rows), series=name)
        matches.append(match)
        print(f"{name} {kind} {budget}  {a} vs {b}  {match['wins_a']}/{len(rows)} "
              f"[{lo:.1%}, {hi:.1%}]  {match['ppg_a']:+.3f}")
    ratings = elo_ratings(rated)
    if len(matches) != 44 or len(rated) != 4300 or len(saved["matches"]) != len(matches):
        raise ValueError("Unexpected tournament size")
    for actual, expected in zip(matches + [ratings], saved["matches"] + [saved["elo"]], strict=True):
        if actual.keys() != expected.keys():
            raise ValueError("Summary fields differ")
        for key, value in actual.items():
            if isinstance(value, str):
                if value != expected[key]:
                    raise ValueError(f"Unexpected {key}: {value}")
            else:
                np.testing.assert_allclose(value, expected[key], err_msg=key)
    print("Elo (4,300 round-robin games)")
    for agent, rating in sorted(ratings.items(), key=lambda item: -item[1]):
        print(f"{agent}  {rating:.0f}")


if __name__ == "__main__":
    phases(*decisions())
    tournaments()
