# Evaluation results

Recorded on 15–16 December 2026. Raw tables are in `results/latest.json` and `results/compute/summary.csv`. Figures are in `plots/`.

Two studies:

- **Compute.** Round robin plus an equal-evaluation ablation. 200 mirrored games per pair, 4 workers. Searchers stop at `max_evals`. The ladder opponent is OpenSpiel MCTS (`os_mcts` at 50 / 200 / 1000 simulations). The equal-budget opponent is the same OpenSpiel agent capped at the same evaluation count.
- **Time.** Expectimax (heuristic and network) versus the registered MCTS, and both of those versus Greedy. 48 mirrored games per pair, 1 worker, move clocks 0.1s, 0.5s, and 1.0s. Search stops at 95% of the clock.

Win rate and points per game are for the first agent. Brackets are 95% confidence intervals.

## Elo

Round robin only, budget 2000 evaluations. Rating starts at 1500, K = 32.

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

MCTS (Simple Heuristic) is the teammate MCTS scored with the shared backend heuristic, 50 games each against Expectimax (Simple Heuristic) and Greedy at 2000 evaluations. Those two results are folded into the ratings above. The other ratings are the 200-game round robin; only Greedy and Expectimax (Simple Heuristic) move, because they are the ones who played the extra matches.

The network leaf is well clear of the field. Among OpenSpiel MCTS settings, 50 simulations ranks above 200 and 1000. Greedy sits between those, ahead of MCTS (Simple Heuristic) and random.

## Round robin

200 games, first agent's win rate.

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

Under a clock, the network still beats MCTS (about 73–75%) and rarely loses to Greedy. The heuristic is roughly level with both MCTS and Greedy; the intervals at 48 games cover a tie. Giving the heuristic and MCTS more time, from 0.1s to 1.0s, does not open a gap.

## Same heuristic, 2000 evaluations

Teammate MCTS with the backend simple heuristic. 50 games. Win rate is the first agent.

| Pair | Win rate | 95% CI | Points per game |
|---|---:|---|---:|
| Expectimax (Simple Heuristic) vs MCTS (Simple Heuristic) | 62.0% | 48.2–74.1% | +0.38 |
| Greedy (Simple Heuristic) vs MCTS (Simple Heuristic) | 64.0% | 50.1–75.9% | +0.40 |

## Figures

- `plots/elo_ranking.png` — round-robin Elo
- `plots/winrate_heatmap.png` — win rate and points per game
- `plots/strength_vs_compute.png` — win rate against the evaluation cap
- `plots/strength_vs_time.png` — win rate against the move clock
