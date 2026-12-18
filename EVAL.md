# Evaluation results

The tables below summarize archived games from 15–16 December 2026. Run this from the repository root to verify the published results without playing new games.

```sh
uv run --project mcts --locked --group contact-training python -m results.reproduce
```

## Source data and statistics

| Input | What it covers |
|---|---|
| `position_quality/positions.jsonl`, `gnu2.jsonl`, `matrix21/decisions.csv` | 41 configurations on the same 1,000 positions from 243 games. One seeded run per stochastic configuration and position. Regret is the loss in GNU two-ply win probability, in percentage points. CPU times include move generation. |
| `position_quality/phase_runs.csv` | NN MCTS with 50 and 5,000 simulations, seeds 42–49. We average the per-position sample standard deviations across positions. Width divides the mean reply edge count by 21, giving each unordered roll equal weight and counting only the first decision on doubles. |
| `results/compute/compute.jsonl` | 4,200 round-robin games and 1,200 games against OpenSpiel MCTS at matching evaluation caps. Four workers, 200 games per pairing and budget. |
| `results/time/time.jsonl` | 720 games across five pairings at three wall-time targets, 48 games per pairing and target, one worker. Here MCTS is the team's Hybrid agent. |
| `results/heuristic_mcts.jsonl` | Two additional 50-game pairings with the team's MCTS using the shared heuristic. |

The three game logs above, in that order, produce [the 44 match summaries and Elo](results/latest.json). Elo uses the 4,300 round-robin games in recorded order. Hybrid MCTS was outside the rating pool. Other run directories, logs and the top-level `results/games.csv` and `results/summary.csv` contain separate or preliminary runs. Exclude them to avoid double counting.

Win rate and points per game are for the first agent. The tables here use 95% Wilson win-rate intervals for individual games. The reproduction command also prints paired 95% percentile bootstrap intervals using 10,000 draws and seed 20261215. It resamples whole source games for paired regret differences and opposite-seat pairs sharing a dice seed for win rates. For example, 31/50 has a paired interval of 50–74%. The two NN regret differences are 0.335 [0.247, 0.428] pp (MCTS 500 minus depth one) and 0.032 [0.009, 0.057] pp (depth one minus depth two).

## Archived and current configurations

- **Expectiminimax.** The released neural tournament adapter tries depths 0 and 1 with `expectimax_backend/model.pt` and keeps the last completed result. The exact historical depth schedule for the compute runs is unavailable. Some archived evaluation counts differ from a replay with the released adapter. The fixed-position study uses explicit depths and a separate native search with Star2 pruning.
- **Budgets.** One MCTS simulation counts as one evaluation. The team's exact bear-off solver is outside that count. Expectiminimax counts leaf evaluations. Equal counts do not imply equal computational work. Wall-time budgets are soft targets. Checks between operations leave a 5% margin, yet the Hybrid agent exceeded 0.1 s on 29 of 956 measured turns against neural Expectiminimax at that target.
- **Doubles.** In archived turn-limited games, the first MCTS decision could exhaust the budget. The second then used the first legal continuation unless an exact solution applied. Both tournament MCTS adapters now reserve half of the budget for the second decision, which can use any unspent balance. Fixed-position MCTS receives the specified simulation budget per decision.
- **Comparisons.** The two tournament Expectiminimax variants differ in evaluator, depth policy and pruning. Even with the shared heuristic, terminal utilities differ. Team MCTS optimizes wins while heuristic Expectiminimax uses signed points. The results compare complete agent configurations.
- **New runs.** [Current commands](README.md#run-new-experiments) include Hybrid MCTS in the round robin and use it as the matched opponent for both search budgets. They write to `runs/`. Use the archived logs for the reported comparisons.

## Elo

Round robin only. Expectiminimax and team MCTS had a 2,000-evaluation turn cap. OpenSpiel MCTS used the simulation counts shown per decision. Rating starts at 1500, K = 32.

| Agent | Elo |
|---|---:|
| Expectimax (Expectimax NN) | 1909 |
| Expectimax (Simple Heuristic) | 1622 |
| OpenSpiel MCTS (50) | 1609 |
| Greedy (Simple Heuristic) | 1574 |
| OpenSpiel MCTS (200) | 1537 |
| OpenSpiel MCTS (1000) | 1520 |
| MCTS (Simple Heuristic) | 1418 |
| Random | 811 |

MCTS (Simple Heuristic) is the team's MCTS scored with the shared backend heuristic, 50 games each against Expectimax (Simple Heuristic) and Greedy at 2000 evaluations. Those two results are folded into the ratings above. The other ratings are the 200-game round robin; only Greedy and Expectimax (Simple Heuristic) move, because they are the ones who played the extra matches.

Neural Expectiminimax had the highest observed Elo. Among OpenSpiel MCTS settings, 50 simulations ranks above 200 and 1000. Greedy sits between those, ahead of MCTS (Simple Heuristic) and random.

## Round robin

200 games per pair, first agent's win rate. In this table MCTS 50, 200 and 1000 denote OpenSpiel MCTS.

| Pair | Win rate | 95% CI | Points per game |
|---|---:|---|---:|
| Random vs Greedy | 2.0% | 0.8–5.0% | −2.44 |
| Random vs Expectimax heuristic | 0.0% | 0.0–1.9% | −2.61 |
| Random vs Expectimax network | 0.0% | 0.0–1.9% | −2.63 |
| Random vs MCTS 50 | 1.0% | 0.3–3.6% | −2.46 |
| Random vs MCTS 200 | 1.0% | 0.3–3.6% | −2.44 |
| Random vs MCTS 1000 | 2.0% | 0.8–5.0% | −2.36 |
| Greedy vs Expectimax heuristic | 48.0% | 41.2–54.9% | −0.13 |
| Greedy vs Expectimax network | 10.5% | 7.0–15.5% | −1.35 |
| Greedy vs MCTS 50 | 50.0% | 43.1–56.9% | +0.03 |
| Greedy vs MCTS 200 | 53.5% | 46.6–60.3% | +0.05 |
| Greedy vs MCTS 1000 | 53.0% | 46.1–59.8% | +0.09 |
| Expectimax heuristic vs network | 15.5% | 11.1–21.2% | −1.09 |
| Expectimax heuristic vs MCTS 50 | 60.5% | 53.6–67.0% | +0.37 |
| Expectimax heuristic vs MCTS 200 | 55.5% | 48.6–62.2% | +0.13 |
| Expectimax heuristic vs MCTS 1000 | 56.0% | 49.1–62.7% | +0.15 |
| Expectimax network vs MCTS 50 | 90.5% | 85.6–93.8% | +1.34 |
| Expectimax network vs MCTS 200 | 87.0% | 81.6–91.0% | +1.10 |
| Expectimax network vs MCTS 1000 | 89.0% | 83.9–92.6% | +1.16 |
| MCTS 50 vs MCTS 200 | 54.5% | 47.6–61.3% | +0.06 |
| MCTS 50 vs MCTS 1000 | 54.0% | 47.1–60.8% | +0.08 |
| MCTS 200 vs MCTS 1000 | 51.5% | 44.6–58.3% | +0.06 |

## Equal evaluation budget

Expectimax versus OpenSpiel MCTS stopped at the same `max_evals`. 200 games. Win rate is Expectimax.

| Leaf | Budget | Win rate | 95% CI | Points per game |
|---|---:|---:|---|---:|
| Heuristic | 500 | 63.5% | 56.6–69.9% | +0.37 |
| Heuristic | 2000 | 64.0% | 57.1–70.3% | +0.44 |
| Heuristic | 10000 | 62.5% | 55.6–68.9% | +0.37 |
| Network | 500 | 92.0% | 87.4–95.0% | +1.28 |
| Network | 2000 | 93.0% | 88.6–95.8% | +1.32 |
| Network | 10000 | 96.0% | 92.3–98.0% | +1.37 |

The heuristic lead stays near 63% as the budget grows. The network lead stays above 90% and is 96% at 10000 evaluations (192 wins in 200).

## Time duel

48 games, one process. Win rate is the first agent.

| Clock | Pair | Win rate | 95% CI | Points per game |
|---|---|---:|---|---:|
| 0.1s | Expectimax heuristic vs MCTS | 37.5% | 25.2–51.6% | −0.42 |
| 0.1s | Expectimax network vs MCTS | 75.0% | 61.2–85.1% | +0.92 |
| 0.1s | Greedy vs Expectimax heuristic | 39.6% | 27.0–53.7% | −0.38 |
| 0.1s | Greedy vs Expectimax network | 8.3% | 3.3–19.6% | −1.67 |
| 0.1s | Greedy vs MCTS | 31.2% | 19.9–45.3% | −0.48 |
| 0.5s | Expectimax heuristic vs MCTS | 45.8% | 32.6–59.7% | −0.13 |
| 0.5s | Expectimax network vs MCTS | 72.9% | 59.0–83.4% | +0.83 |
| 0.5s | Greedy vs Expectimax heuristic | 50.0% | 36.4–63.6% | −0.10 |
| 0.5s | Greedy vs Expectimax network | 12.5% | 5.9–24.7% | −1.42 |
| 0.5s | Greedy vs MCTS | 25.0% | 14.9–38.8% | −0.58 |
| 1.0s | Expectimax heuristic vs MCTS | 39.6% | 27.0–53.7% | −0.13 |
| 1.0s | Expectimax network vs MCTS | 72.9% | 59.0–83.4% | +0.94 |
| 1.0s | Greedy vs Expectimax heuristic | 39.6% | 27.0–53.7% | −0.33 |
| 1.0s | Greedy vs Expectimax network | 18.8% | 10.2–31.9% | −1.15 |
| 1.0s | Greedy vs MCTS | 37.5% | 25.2–51.6% | −0.40 |

Neural Expectiminimax won 35–36 of 48 games against Hybrid MCTS at each time target. Heuristic Expectiminimax won 18–22 of 48. Its Wilson intervals include 50% at all three targets.

## Same heuristic, 2000 evaluations

Team MCTS with the backend simple heuristic. 50 games. Win rate is the first agent.

| Pair | Win rate | 95% CI | Points per game |
|---|---:|---|---:|
| Expectimax (Simple Heuristic) vs MCTS (Simple Heuristic) | 62.0% | 48.2–74.1% | +0.38 |
| Greedy (Simple Heuristic) vs MCTS (Simple Heuristic) | 64.0% | 50.1–75.9% | +0.40 |

## Figures

To regenerate the four figures from the verified summaries in a separate directory, run the following in the full Linux environment.

```sh
uv pip install --python .venv/bin/python matplotlib
python plot_results.py --results results/latest.json --out runs/plots
```

The archived figures are listed below.

- `plots/elo_ranking.png` — round-robin Elo
- `plots/winrate_heatmap.png` — win rate and points per game
- `plots/strength_vs_compute.png` — win rate against the evaluation cap
- `plots/strength_vs_time.png` — win rate against the move clock
