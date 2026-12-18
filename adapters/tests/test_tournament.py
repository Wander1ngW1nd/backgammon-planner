"""Protect previous data and preserve the configuration of interrupted runs."""

import json

import pytest

import evaluate


def test_reject_nonempty_output(tmp_path):
    previous = tmp_path / "latest.json"
    previous.write_text("saved result")
    with pytest.raises(SystemExit, match="empty"):
        evaluate.main(["--quick", "--output", str(tmp_path)])
    assert previous.read_text() == "saved result"
    assert list(tmp_path.iterdir()) == [previous]


@pytest.mark.parametrize("args", [["--games", "3"], ["--mode", "both", "--workers", "2"]])
def test_invalid_study(args):
    with pytest.raises(SystemExit, match="even|workers"):
        evaluate.main(args)


def test_save_before_first_game(tmp_path, monkeypatch):
    def interrupted(task):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(evaluate, "_worker", interrupted)
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="interrupted"):
        evaluate.main(["--quick", "--seed", "42"])
    config, = (tmp_path / "runs").glob("*/config.json")
    plan = json.loads(config.read_text())
    assert plan["seed"] == 42
    assert len(plan["tasks"]) == 4
    assert plan["tasks"][0]["seed"] == 42
    assert plan["network_checkpoint"] is None
