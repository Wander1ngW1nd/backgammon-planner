"""Join independent agent choices with a frozen GNU evaluation."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from .positions import PHASES
from .reference import read


def score(row, ref, choice):
    values = ref["values"]
    if len(values) != row["choices"] or row["id"] != ref["id"]:
        raise ValueError("Reference mismatch")
    best = max(values.values())
    played = values[choice["chosen"]]
    return dict(**choice, phase=row["phase"], game_seed=row["game_seed"],
                dice="".join(map(str, row["roll"])), choices=row["choices"],
                ply=ref["ply"], best_id=max(values, key=values.get), best=best,
                played=played, regret_pp=100 * (best - played),
                spread_pp=100 * (best - min(values.values())))


def summarize(rows):
    losses = np.array([r["regret_pp"] for r in rows])
    wall = np.array([float(r["ms"]) for r in rows])
    cpu = np.array([float(r["cpu_ms"]) for r in rows])
    return dict(n=len(rows), mean_pp=losses.mean(), p95_pp=np.percentile(losses, 95),
                within_01_pct=100 * np.mean(losses <= 0.1),
                above_5_pct=100 * np.mean(losses > 5),
                mean_ms=wall.mean(), median_ms=np.median(wall), p95_ms=np.percentile(wall, 95),
                mean_cpu_ms=cpu.mean(), median_cpu_ms=np.median(cpu), p95_cpu_ms=np.percentile(cpu, 95))


def write(path, rows):
    with path.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired_intervals(groups, positions):
    """Resample complete source games, preserving shared positions across agents."""
    names = list(groups)
    seeds = sorted({row["game_seed"] for row in positions.values()})
    index = {seed: i for i, seed in enumerate(seeds)}
    totals = np.zeros((len(seeds), len(names)))
    counts = np.zeros(len(seeds))
    for ident, row in positions.items():
        i = index[row["game_seed"]]
        counts[i] += 1
        totals[i] += [groups[name][ident]["regret_pp"] for name in names]
    rng = np.random.default_rng(20261215)
    weights = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=10000)
    means = (weights @ totals) / (weights @ counts)[:, None]
    observed = totals.sum(axis=0) / counts.sum()
    for i, first in enumerate(names):
        for j in range(i + 1, len(names)):
            lo, hi = np.quantile(means[:, i] - means[:, j], [0.025, 0.975])
            yield dict(first=first, second=names[j], delta_pp=observed[i] - observed[j],
                       low_pp=lo, high_pp=hi)


def search_effects(groups):
    """Match search to greedy with the identical evaluator on every board."""
    for name, decisions in groups.items():
        planner, _, value = name.partition("-")
        base = groups.get(f"greedy-{value}")
        if planner == "greedy" or not base:
            continue
        for phase in ("all", *PHASES):
            pairs = [(base[i], r) for i, r in decisions.items()
                     if phase == "all" or r["phase"] == phase]
            if not pairs:
                continue
            gain = np.array([a["regret_pp"] - b["regret_pp"] for a, b in pairs])
            yield dict(agent=name, group=phase, n=len(pairs),
                       changed=sum(a["chosen"] != b["chosen"] for a, b in pairs),
                       improved=int((gain > 0.1).sum()), worse=int((gain < -0.1).sum()),
                       close=int((abs(gain) <= 0.1).sum()), mean_gain_pp=gain.mean())


def report(source, reference, inputs, output):
    positions = {r["id"]: r for r in read(source)}
    refs = read(reference)
    if len({(r["ply"], r["gnubg"]) for r in refs}) != 1:
        raise ValueError("Expected one GNU version and depth")
    lookup = {r["id"]: r for r in refs}
    if len(lookup) != len(refs) or set(lookup) != set(positions):
        raise ValueError("Expected one reference per position")
    groups = defaultdict(dict)
    for path in inputs:
        with path.open() as src:
            for choice in csv.DictReader(src):
                ident = choice["id"]
                agent = groups[choice["agent"]]
                if ident in agent:
                    raise ValueError("Duplicate agent decision")
                agent[ident] = score(positions[ident], lookup[ident], choice)
    if not groups or any(set(g) != set(positions) for g in groups.values()):
        raise ValueError("Expected complete, matched runs for every agent")
    summary, details = [], []
    for name, group in groups.items():
        rows = list(group.values())
        details.extend(rows)
        splits = {"all": rows, **{p: [r for r in rows if r["phase"] == p] for p in PHASES},
                  "double": [r for r in rows if r["dice"][0] == r["dice"][1]],
                  "many": [r for r in rows if r["choices"] >= 30],
                  "informative": [r for r in rows if r["spread_pp"] > 0.1]}
        for tag, subset in splits.items():
            if subset:
                summary.append(dict(agent=name, group=tag, **summarize(subset)))
    output.mkdir(parents=True, exist_ok=False)
    write(output / "summary.csv", summary)
    effects = list(search_effects(groups))
    if effects:
        write(output / "effects.csv", effects)
    if len(groups) > 1:
        write(output / "pairs.csv", list(paired_intervals(groups, positions)))
    write(output / "decisions.csv", sorted(details, key=lambda r: -r["regret_pp"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    report(args.source, args.reference, args.runs, args.output)
