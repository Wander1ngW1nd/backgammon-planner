"""Native parity and pruning checks. No depth-two searches in tests."""

import csv

import pytest

from .native import ROOT, measure
from .reference import read


@pytest.fixture(scope="module")
def examples(tmp_path_factory):
    data = read(ROOT / "positions.jsonl")
    rows = [
        next(r for r in data if r["phase"] == phase and (r["roll"][0] == r["roll"][1]) == double)
        for phase in ("opening", "contact", "bar", "race", "bearoff")
        for double in (True, False)
    ]
    output = tmp_path_factory.mktemp("native") / "moves.csv"
    measure(rows, output)
    with output.open() as f:
        return {(r["id"], r["agent"]): r for r in csv.DictReader(f)}


def test_native_matches_pilot(examples):
    with (ROOT / "pilot.csv").open() as f:
        pilot = {(r["id"], r["agent"]): r["chosen"] for r in csv.DictReader(f)}
    for (ident, agent), r in examples.items():
        assert r["chosen"] == pilot[ident, agent.replace("star2-d1-", "expect1-")]


def test_bounded_search(examples):
    saved = 0
    for (ident, agent), r in examples.items():
        if agent.startswith("star2-d1-"):
            full = examples[ident, agent.replace("star2-d1-", "expect1-")]
            assert r["chosen"] == full["chosen"]
            assert float(r["score"]) == pytest.approx(float(full["score"]), abs=1e-5)
            assert int(r["leaves"]) <= int(full["leaves"])
            saved += int(r["cutoffs"])
    assert saved > 0


def test_budget_and_reply_counters(tmp_path):
    path = tmp_path / "sweep.csv"
    measure(read(ROOT / "positions.jsonl")[:2], path, "sweep")
    with path.open() as f:
        for r in csv.DictReader(f):
            budget = int(r["agent"].split("-")[-1])
            assert int(r["simulations"]) in (budget, 2 * budget)
            assert 0 <= int(r["replies"]) <= int(r["simulations"])
