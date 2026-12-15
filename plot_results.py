"""Draw the four study figures from ``results/latest.json``.

    python plot_results.py
    python plot_results.py --results results/latest.json --out plots

Figures, 300 dpi: win-rate heatmap, Elo bars, strength against time,
strength against the evaluation budget.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _label(spec: str) -> str:
    name, _, args = spec.partition(":")
    values = {}
    for part in args.split(","):
        if "=" in part:
            key, value = part.split("=", 1)
            values[key] = value
    if name == "os_mcts":
        if "time_limit" in values and float(values.get("simulations", "0")) >= 100000:
            return f"os_mcts@{values['time_limit']}s"
        return f"os_mcts_{values.get('simulations', '?')}"
    if name == "expectimax":
        kind = "epistmax" if values.get("leaf") == "network" else "star2"
        if "max_evals" in values and "time_limit" not in values:
            return f"{kind}@{values['max_evals']}"
        if "time_limit" in values:
            return f"{kind}@{values['time_limit']}s"
        return kind
    if name == "mcts":
        if "max_evals" in values and "time_limit" not in values:
            return f"mcts@{values['max_evals']}"
        if "time_limit" in values:
            return f"mcts@{values['time_limit']}s"
        return "mcts"
    return name


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _heatmap(matches: list[dict], path: Path) -> None:
    robin = [match for match in matches if match["series"] == "round_robin"]
    names = []
    for match in robin:
        for spec in (match["a"], match["b"]):
            label = _label(spec)
            if label not in names:
                names.append(label)
    size = len(names)
    win = np.full((size, size), np.nan)
    ppg = np.full((size, size), np.nan)
    index = {name: i for i, name in enumerate(names)}
    for match in robin:
        i, j = index[_label(match["a"])], index[_label(match["b"])]
        if _finite(match["win_rate_a"]):
            win[i, j] = match["win_rate_a"]
            win[j, i] = 1.0 - match["win_rate_a"]
        if _finite(match["ppg_a"]):
            ppg[i, j] = match["ppg_a"]
            ppg[j, i] = -match["ppg_a"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for axis, matrix, title, fmt in (
        (axes[0], win, "Win rate of row vs column", lambda v: f"{100 * v:.0f}%"),
        (axes[1], ppg, "Points per game of row vs column", lambda v: f"{v:+.2f}"),
    ):
        image = axis.imshow(matrix, cmap="viridis", vmin=None if title.startswith("Points") else 0,
                            vmax=None if title.startswith("Points") else 1)
        axis.set_xticks(range(size), names, rotation=40, ha="right")
        axis.set_yticks(range(size), names)
        axis.set_title(title)
        for row in range(size):
            for col in range(size):
                if math.isfinite(matrix[row, col]):
                    axis.text(col, row, fmt(matrix[row, col]), ha="center", va="center", color="white", fontsize=8)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _elo(ratings: dict, path: Path) -> None:
    items = sorted(ratings.items(), key=lambda item: item[1])
    labels = [_label(spec) for spec, _rating in items]
    values = [rating for _spec, rating in items]
    colors = ["#DD8452" if label.startswith("os_mcts") else "#4C72B0" for label in labels]
    fig, axis = plt.subplots(figsize=(8, 4.8))
    axis.barh(labels, values, color=colors)
    axis.axvline(1500, color="0.5", lw=0.8, ls="--")
    axis.set_xlabel("Elo")
    axis.set_title("Round-robin Elo")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _strength(matches: list[dict], series: str, xlabel: str, path: Path, empty: str) -> None:
    rows = [match for match in matches if match["series"] == series and match["budget"] is not None]
    rows.sort(key=lambda match: float(match["budget"]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    if not rows:
        for axis in axes:
            axis.axis("off")
        axes[0].text(0.5, 0.5, empty, ha="center", va="center")
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)
        return

    groups: dict[str, list] = {}
    for match in rows:
        groups.setdefault(_label(match["a"]).split("@", 1)[0], []).append(match)
    colors = ("#4C72B0", "#C44E52", "#55A868", "#8172B3")
    opponents = {_label(match["b"]).split("@", 1)[0] for match in rows}
    opponent = next(iter(opponents)) if len(opponents) == 1 else "budget-matched opponent"
    for index, (name, group) in enumerate(groups.items()):
        group.sort(key=lambda match: float(match["budget"]))
        budgets = [float(match["budget"]) for match in group]
        win = [match["win_rate_a"] for match in group]
        win_err = np.clip(np.array([
            [match["win_rate_a"] - match["win_rate_ci"][0], match["win_rate_ci"][1] - match["win_rate_a"]]
            for match in group
        ]).T, 0, None)
        ppg = [match["ppg_a"] for match in group]
        ppg_err = np.clip(np.array([
            [match["ppg_a"] - match["ppg_ci"][0], match["ppg_ci"][1] - match["ppg_a"]]
            for match in group
        ]).T, 0, None)
        color = colors[index % len(colors)]
        axes[0].errorbar(budgets, win, yerr=win_err, marker="o", capsize=3, color=color, label=name)
        if float(np.max(ppg_err)) > 0:
            axes[1].errorbar(budgets, ppg, yerr=ppg_err, marker="o", capsize=3, color=color, label=name)
        else:
            axes[1].plot(budgets, ppg, marker="o", color=color, label=name)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("Win rate")
    axes[0].set_title(f"Win rate vs {opponent}")
    axes[0].legend(fontsize=8)
    axes[1].axhline(0, color="0.5", lw=0.8, ls="--")
    axes[1].set_ylabel("Points per game")
    axes[1].set_title(f"PPG vs {opponent}")
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.set_xlabel(xlabel)
        if "Time" in xlabel:
            axis.set_xlim(0, 2.2)
        else:
            axis.set_xscale("log")
            axis.set_xlim(200, 20000)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot(payload: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    matches = payload["matches"]
    _heatmap(matches, out / "winrate_heatmap.png")
    _elo(payload.get("elo", {}), out / "elo_ranking.png")
    _strength(
        matches, "ablation_time", "Time limit per move (s)", out / "strength_vs_time.png",
        "No time-budget matches in this file.",
    )
    _strength(
        matches, "ablation_compute", "Evaluation limit per move", out / "strength_vs_compute.png",
        "No evaluation-budget matches in this file.",
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Plot backgammon evaluation results")
    parser.add_argument("--results", type=Path, default=Path("results/latest.json"))
    parser.add_argument("--out", type=Path, default=Path("plots"))
    args = parser.parse_args(argv)
    payload = json.loads(args.results.read_text())
    plot(payload, args.out)
    print(f"Wrote plots to {args.out.resolve()}")


if __name__ == "__main__":
    main()
