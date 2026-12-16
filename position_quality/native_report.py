"""Audit native parity, search cost, root branching and the chance-node ablation."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .native import ROOT
from .reference import read
from .report import score, summarize, write


def audit(source, pilot, positions, refs):
    groups = defaultdict(dict)
    for r in source:
        i = r["id"]
        group = groups[r["agent"]]
        if i in group:
            raise ValueError(f"Duplicate {i}")
        group[i] = score(positions[i], refs[i], r)
    result = []
    for name in sorted(groups):
        records = groups[name]
        if records.keys() != positions.keys():
            raise ValueError(f"Incomplete run for {name}")
        rows = list(records.values())
        is_star = name.startswith("star2-d1-")
        prior = name.replace("star2-d1-", "expect1-")
        if is_star:
            for i, r in records.items():
                full = groups[prior][i]
                if (
                    r["chosen"] != full["chosen"]
                    or abs(float(r["score"]) - float(full["score"])) > 1e-5
                ):
                    raise ValueError(f"Star2 mismatch {i}, {name}")
        splits = {"all": rows}
        if name.startswith("uct"):
            # Isolate single decisions. On doubles the second decision may
            # depend on N, and the total simulation budget can change.
            for lo, hi in [(1, 5), (6, 15), (16, 30), (31, 10000)]:
                splits[f"K{lo}"] = [
                    r
                    for r in rows
                    if r["dice"][0] != r["dice"][1] and lo <= int(r["branches"]) <= hi
                ]
        for tag, subset in splits.items():
            if not subset:
                continue

            def avg(key, rows=subset):
                return mean(float(r[key]) for r in rows)

            simulations = sum(int(r["simulations"]) for r in subset)
            reply = 100 * sum(int(r["replies"]) for r in subset) / simulations if simulations else 0
            mismatches = (
                sum(pilot[r["id"], prior] != r["chosen"] for r in subset)
                if tag == "all" and (rows[0]["id"], prior) in pilot
                else ""
            )
            result.append(
                dict(
                    agent=name,
                    group=tag,
                    **summarize(subset),
                    search_cpu_ms=avg("search_cpu_ms"),
                    reply_pct=reply,
                    leaves=avg("leaves"),
                    cutoffs=avg("cutoffs"),
                    probes=avg("probes"),
                    prior_mismatches=mismatches,
                )
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    positions = {r["id"]: r for r in read(ROOT / "positions.jsonl")}
    refs = {r["id"]: r for r in read(ROOT / "gnu2.jsonl")}
    with (ROOT / "pilot.csv").open() as f:
        pilot = {(r["id"], r["agent"]): r["chosen"] for r in csv.DictReader(f)}
    results = []
    for path in args.inputs:
        with path.open() as f:
            results.extend(audit(csv.DictReader(f), pilot, positions, refs))
    write(args.output, results)
