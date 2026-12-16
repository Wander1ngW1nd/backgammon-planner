import csv

import pytest

from . import matrix


def test_design():
    variants = list(matrix.variants())
    assert len({v[0] for v in variants}) == len(variants) == 41
    assert all(v[-1] for v in variants)
    assert sum(v[1] == "random" for v in variants) == 1
    for value in ("pip", "rich", "hybrid", "net"):
        active = [v for v in variants if v[2] == value]
        assert [v[3] for v in active if v[1] == "star2"] == [1, 2]
        assert [v[4] for v in active if v[1] == "uct"] == [50, 100, 200, 500, 1000, 2000, 5000]


def test_aggregation(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "corpus", lambda: [{"id": i, "choices": 2} for i in ("a", "b")])
    monkeypatch.setattr(
        matrix,
        "read",
        lambda _: [{"id": i, "ply": 2, "values": {"x": 0.55, "y": 0.50}} for i in ("a", "b")],
    )
    for i, ident in enumerate(("a", "b")):
        with (tmp_path / f"{i:04d}.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "agent", "chosen", "seed", "ms", "cpu_ms", "simulations"])
            for name, _, _, _, budget, _ in matrix.variants():
                writer.writerow([ident, name, "xy"[i], 1, 10, i + 1, budget])
    out = tmp_path / "table"
    matrix.aggregate(tmp_path, out)
    with (out / "means.csv").open() as f:
        summary = list(csv.DictReader(f))
    assert len(summary) == 41
    assert all(
        float(r["regret_pp"]) == pytest.approx(2.5) and float(r["cpu_ms"]) == 1.5 for r in summary
    )
    with (tmp_path / "0000.csv").open("a") as f:
        f.write("a,random,x,1,1,1,1\n")
    with pytest.raises(ValueError, match="duplicate"):
        matrix.aggregate(tmp_path, out)
