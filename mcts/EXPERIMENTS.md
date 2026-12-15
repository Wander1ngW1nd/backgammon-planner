# Backgammon MCTS experiment log

Backfilled on 2026-12-15. This log records why we ran each experiment, what changed, and which results repeated on fresh dice. The project implements a checker-play planner for short backgammon, with a single-game win as its objective.

## Setup and controls

- OpenSpiel 2.0.2, Python 3.12.12, Linux. Dependencies are locked in [uv.lock](uv.lock). The backend was `pyspiel.load_game("backgammon(scoring_type=winloss_scoring)")`, using standard 15-checker backgammon, no doubling cube, and OpenSpiel's default `max_player_turns=500`. A win is +1, a loss −1, and a draw 0.
- The [shared planner API](../expectimax_backend/planner_api.py) takes one decision after the roll and returns an action ID. [OpenSpielBot](../expectimax_backend/openspiel_bot.py) bridges it to `pyspiel.evaluate_bots`. OpenSpiel can represent a double as two successive decisions by the same player, so the search budget is per API decision.
- For each dice seed, we played twice and swapped sides. The planner and opponent each had their own fixed RNG seed within a pair. Matchups using the same seed series can be compared pair by pair. When reported, 95% percentile bootstrap intervals use 10,000 resamples of whole dice pairs.
- Reported times are medians of **CPU time** per decision with more than one legal action, on one Intel Core i5-11400H. They describe the recorded runs. Process concurrency and the positions reached varied between runs.
- The checked runner verified that each output was legal and the input state's serialized representation stayed the same. A first long baseline run was interrupted before it wrote its results. The reported sample uses the restarted run with a checkpoint after each completed pair.

### Opponents

| Name | Decision rule |
|---|---|
| Uniform | OpenSpiel's built-in uniform random bot, sampled over legal action IDs. |
| Basic greedy | One-step lookahead. In contact positions, each side gets `-pips + 4 × closed home points − 2 × single checkers`. In a race, each side gets `-pips + 0.25 × borne-off checkers`. Maximize the difference between the two sides. Pips are the summed distances to bear off, with 25 for a checker on the bar. |
| Pip-only greedy | One-step lookahead that maximizes the pip-count lead. |
| Rich greedy | One-step lookahead using the same checker-position evaluation as the rich-leaf MCTS. This is the main control for measuring the value of search beyond the evaluator. |
| Native MCTS | OpenSpiel's C++ `MCTSBot` with UCT, `c = sqrt(2)`, 200 iterations, one uniform rollout per leaf and solver mode disabled. [OpenSpiel implementation](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/algorithms/mcts.h) |

Greedy comparators used seeded tie-breaking. Wins or losses reached by a candidate move take precedence over a positional evaluation.

### Seed series

| ID | Generator seed | Size | Purpose |
|---|---:|---:|---|
| D | 27497 | 32 pairs | Shared development set. The native MCTS control uses the first 16 pairs; the 800-iteration simple-leaf test uses the first 24. |
| D+ | 27497 | Pairs 33–64 | Independent continuation within the same generator stream, used for the sparse two-turn diagnostic. |
| H1 | 61416743 | 48 pairs | Fresh rich-leaf validation against basic greedy. |
| H2 | 77510977 | 32 pairs | Fresh rich-leaf validation against pip-only greedy. |
| H3 | 469124607 | 64 pairs | Frozen comparison against rich greedy. The all-roll opponent-reply reference uses the first 32 pairs. |
| H4 | 92714809 | 32 pairs | Independent replication of the search-budget comparison. |
| H5 | 726543 | 32 pairs | Independent check of the short heuristic rollout against rich greedy. |
| G0 | 319696903 | 32 pairs | Screen the GNU-trained contact evaluators against Rich greedy. |
| G1 | 730042159 | 64 pairs | Fresh confirmation of the frozen G0 winner against Rich greedy. |
| G2 | 1894237511 | 64 pairs | Independent replication of the same frozen comparison. |
| G3 | 2026121501 | 128 pairs | Fresh search-versus-greedy review series with the shared contact model. |

Triplets are generated in order as `(dice_seed, planner_seed, opponent_seed)`:

```python
rng = random.Random(series_seed)
seeds = [tuple(rng.randrange(1, 2**31 - 1) for _ in range(3)) for _ in range(pair_count)]
```

D+ uses the same generator and discards the first 32 triplets. Opening tests use planner seeds `0..19` for the main runs and `0..11` for the separate 1,000-iteration random-rollout run. Both orders of independent checker moves count as the same opening recommendation.

## E0. Validate the rules and planner wiring

**Question.** Does the planner return legal actions, manage the two parts of an OpenSpiel double, and keep chance and player decisions distinct?

**Checks.** Ran the opening 3–1, the 6–6 double, forced pass, terminal and pre-roll input validation, and repeatability under a fixed seed. Small trees with known answers checked nonuniform chance weights, the opponent's choice, and win/loss normalization. Two instances completed a game through the native OpenSpiel runner.

**Decision.** Use OpenSpiel as the test backend while keeping the project's own `GameState` interface.

## E1. Establish the initial random-rollout baseline

**Question.** Does vanilla UCT with uniform random playouts provide useful decisions at 64 or 200 iterations?

**Change.** UCT uses `c = sqrt(2)`. Sample future dice by their probabilities, play uniformly random legal actions after leaving the tree, and select the most-visited root action. Total reward breaks a visit tie. The game reward is binary win/loss, with 0 for a draw.

| Opponent | 64 iterations, wins | 200 iterations, wins |
|---|---:|---:|
| Uniform | 49/64 | 63/64 |
| Basic greedy | 0/64 | 2/64 |

All 256 games finished. Across 10,704 checked decisions, the planner performed 1,213,656 search iterations. Median CPU time across the two opponents was 65.0 ms at 64 iterations and 183.7 ms at 200.

**Controls.** Basic greedy beat Uniform 64/64. On the first 32 matched games against Basic greedy, native MCTS won 3/32 and our vanilla MCTS won 0/32. This showed that a second implementation with random playouts also struggled in this budget range.

| Opening | Reference move | Random rollout, 64 | Random rollout, 200 | Random rollout, 1,000 |
|---|---|---:|---:|---:|
| 3–1 | `8/5 6/5` | 1/20 | 0/20 | 1/12 |
| 4–2 | `8/4 6/4` | 1/20 | 1/20 | 3/12 |
| 6–1 | `13/7 8/7` | 5/20 | 5/20 | 2/12 |
| **Total** | | **7/60** | **6/60** | **6/36** |

The opening references are established practical recommendations. [Tom Keith, How to Play the Opening Rolls](https://www.bkgm.com/openings.html)

**Decision.** Keep random rollouts as a baseline. Investigate what the policy evaluates after it leaves the explored tree.

## E2. Replace random playouts with a position evaluation

**Question.** Are the weak results mainly caused by the small search budget or by the feedback from uniform random playouts?

**Depth measurement.** On the three reference openings with 20 seeds each, vanilla UCT at 200 iterations took an opponent action inside the tree in 1,063 of 12,000 iterations (8.9%). In the rest, any opponent action was delegated to the random rollout. The finite-budget tree was mostly evaluating moves before it had actually explored an opponent reply.

**Controlled change.** Evaluate a nonterminal leaf as `tanh(basic_score / 25)`. Use exact terminal scores and keep the tree policy, root selection, dice seeds, opponent, and 200-iteration budget fixed.

| Candidate against Basic greedy | Wins | Median CPU time where available |
|---|---:|---:|
| Random rollout, 200 | 2/64 | 138.5 ms |
| Simple static leaf, 200 | 34/64 | 7.2 ms |
| Simple leaf, 800, first 24 D pairs | 25/48 | 25.1 ms |
| Simple leaf, 200, same first 24 D pairs | 23/48 | |
| Same score, greedy full opponent reply with top-eight root moves, 128 iterations | 40/64 | 29.0 ms |
| Same score, merge equivalent successors and dice and shortlist top seven/four, 200 iterations | 32/64 | 15.7 ms |
| Same shortlisted tree with a full opponent-reply horizon, 200 iterations | 39/64 | 40.8 ms |

The simple leaf also matched 51/60 reference openings at 200 iterations. Both the smaller search cost and the win rate made the evaluation method the clearest initial improvement. Using an evaluation in place of a rollout is an established MCTS variant. [Baier and Winands, Monte-Carlo Tree Search and Minimax Hybrids with Heuristic Evaluation Functions](https://cris.maastrichtuniversity.nl/en/publications/monte-carlo-tree-search-and-minimax-hybrids-with-heuristic-evalua/)

## E3. Improve the board evaluation and validate the first usable planner

**Question.** Can a position evaluation distinguish real tactical exposure and race progress more accurately than counting isolated checkers equally?

**Change.** The richer contact score estimates direct hit exposure and approximate pip loss, rewards blocks and chains of adjacent blocks, advanced anchors, and closed home points, and accounts for checkers on the bar. In a separated race it uses pips, the number of checkers remaining, and the rear checker. `tanh(score / 25)` scales the score and the search handles exact terminal outcomes. The evaluator is injected into the generic MCTS, with an OpenSpiel adapter and a board-count interface for the project's own backend. [Evaluation code](backgammon_evaluation.py) · [MCTS implementation](mcts.py)

| Candidate on D, 200 iterations unless greedy | Against Basic greedy | Against Rich greedy |
|---|---:|---:|
| Simple-leaf UCT, `c = sqrt(2)` | 34/64 | |
| Rich greedy | 46/64 | |
| Rich-leaf UCT, `c = sqrt(2)` | 48/64 | 22/64 |
| Rich-leaf UCT, `c = 0.35` | 45/64 | 25/64 |
| Rich-leaf UCT, `c = 0.70` | 44/64 | 34/64 |
| Rich-leaf UCT, `c = 0.70`, 750 iterations | 43/64 | 28/64 |

**Held-out result.** Rich-leaf UCT with the original 200-iteration budget won **68/96** against Basic greedy on H1 (paired 95% CI 62.5–79.2%) and **64/64** against Pip-only greedy on H2. The integrated code reproduced every H1 match outcome from the prototype. The final runs checked 6,148 decisions and matched the reference moves on 60/60 opening tests. Median searched-decision CPU times were 5.4 ms on H1 and 5.6 ms on H2.

**Decision.** Keep the richer evaluator as the tested backgammon configuration. The paired development comparison against Basic greedy attributes a gain of 21.9 percentage points to the richer leaf score over the simple one (95% interval +9.4 to +34.4 pp). Rich greedy alone also improved substantially, so test the marginal value of search with that score held fixed.

## E4. Test search against greedy play with the same evaluator

**Question.** Does search itself add value over a greedy agent using exactly the same position evaluation? We fixed Rich greedy as the opponent and tested the root criterion, how to allocate search, and how far to play out a reply.

| Candidate | Development D | Fresh check |
|---|---:|---:|
| Current rich-leaf UCT, 200, most visits | 22/64 | H3 65/128, H4 43/64 |
| Same UCT, highest raw mean at the root | 24/64 | |
| PUCT with evaluator priors, mean at root | 40/64 | H3 62/128 |
| Same PUCT, most visits at root | 31/64 | |
| MCTS with a greedy opponent reply and shared stratified first rolls | 41/64 | H5 28/64. Static-leaf control on H5 33/64. |
| All-roll opponent reply, shallow expectiminimax reference | 36/64 | First 32 H3 pairs 33/64 |
| Two-turn common-roll lookahead, no MCTS tree | 44/64 | D+ 31/64, H3 76/128 |
| Same two-turn lookahead, independent rolls per candidate | 33/64 | |

PUCT used 200 iterations, `c = 0.65`, a softmax temperature of 0.16, four evaluator-based pseudo-visits, top ten distinct root successors, top five at deeper decisions, and 21 weighted regular dice outcomes. The greedy-reply MCTS used 128 iterations, `c = 0.6`, a four-move root shortlist, and shared stratified next rolls. The two-turn reference used the best four immediate candidates and six common dice scenarios for the opponent's full turn and our next full turn. It combined 20% immediate score with 80% scenario score. The all-roll reference used five candidates and the full distribution of the opponent's roll, weighted 25% immediate score and 75% expected score after the reply.

**What held up.** PUCT and greedy-rollout gains on D did not replicate. On H3 the common-roll reference beat Rich greedy 76/128, but the paired improvement over current MCTS was +8.6 pp with a 95% interval of −1.6 to +18.0 pp. The same method scored 31/64 on D+. These results leave the value of replacing the current search uncertain.

### Change only the budget

| Budget | H3 wins | H4 wins | Total |
|---|---:|---:|---:|
| 200 | 65/128 | 43/64 | 108/192 |
| 1,000 | 76/128 | 39/64 | 115/192 |

The pooled paired difference was **+3.6 pp** (95% interval **−5.2 to +12.5 pp**). Median searched-decision CPU time was 11.5 → 31.0 ms on H3 and 5.1 → 29.4 ms on H4. On the same three openings with 12 seeds each, the fraction of leaf evaluations reached after an actual opponent action grew from 496/7,200 (6.9%) to 15,331/36,000 (42.6%).

**Decision.** Keep 200 iterations as the tested default. A larger budget clearly deepened the tree. The observed win-rate gain was too uncertain to justify the extra time as a default. In the first two validation sets the current MCTS and Rich greedy were substantially closer than the development result alone suggested. [Kocsis and Szepesvári, Bandit Based Monte-Carlo Planning](https://aima.cs.berkeley.edu/~russell/classes/cs294/s11/readings/Kocsis%2BSzepesvari:2006.pdf)

## E5. Solve small bear-off races exactly

**Question.** Does the current planner make avoidable mistakes in a phase where both the legal continuations and their exact winning probabilities can be computed?

**Fixed position suite.** Generate Rich greedy self-play with seed generator `86201624`. In each source game, keep the first unique decision with unequal action values, with one to four checkers per player, all in their home boards. Deduplicate by the two oriented home layouts, dice, and whether the decision is the first or second part of the roll. The first 64 informative positions came from 3,624 games and include 11 second decisions on doubles. This suite deliberately measures choices that matter, so it is unsuitable for estimating how often such choices arise in general play. [Frozen positions](experiments/bearoff_positions.json)

**Exact reference.** In an unobstructed bear-off race, every nonterminal turn reduces remaining pips. For each of the 21 dice outcomes, enumerate legal complete turns and choose the continuation that minimizes the opponent's win probability before their next roll. Average over those dice outcomes with weights 1 for doubles and 2 for nondoubles, divided by 36. A finished race has exact win/loss value. The OpenSpiel adapter compares full continuations of a split double and uses the ordinary planner if the game could hit the engine's turn cap. [Bearing-off rules](https://usbgf.org/backgammon-basics-how-to-play/#bearing-off) · [Solver](bearoff.py)

The pure move generator matched OpenSpiel's full-turn successor layouts on all 1,344 cross-checks, covering the 21 dice outcomes for the chance position associated with each fixture. Hand checks include one checker per player on point 1, two checkers on point 6 against one on point 1, and three checkers on point 1 against one on point 1. The respective next-player win chances are 1, 4/36, and 6/36. We also checked that the adapter declines opening and cap-constrained states.

| Method | Optimal choices | Mean missed win probability | Largest miss |
|---|---:|---:|---:|
| Rich greedy | 56/64 | 0.87 pp | 18.52 pp |
| Rich-leaf MCTS, 200 | 49/64 | 4.01 pp | 52.26 pp |
| Rich-leaf MCTS, 1,000 | 55/64 | 2.84 pp | 65.33 pp |
| Rich-leaf MCTS with exact solver | 64/64 | 0.00 pp | 0.00 pp |

Missed win probability is the best exact value for the current roll minus the exact value of the chosen action, assuming optimal continuation by both players. For example, fixture 33 rolls 4–1. At 200 iterations MCTS played `4/3 4/Off` (18.6%), while the exact continuation starts with `4/Off 1/Off` (70.9%). Achieving 64/64 reproduces the exact reference on its stated domain. The independent move-generation checks verify how that domain maps to OpenSpiel.

**Full-game check.** Replayed H3 and H4 with identical opponents and dice seeds. The exact action hook was used on 12 non-forced decisions in 11 of the 192 games. It changed no W/L outcomes (65/128 on H3 and 43/64 on H4, identical game by game to the prior baseline). Counting forced actions in the preliminary prototype gave 26 uses in 21 games. Injecting the same exact values into eligible MCTS leaves as well as solving the root subgame also left all 192 outcomes identical. The integrated hook's median CPU time was 0.11 ms on H3 and 0.13 ms on H4. A synthetic cold-cache calculation with four checkers each on point 6 took about 0.49 s wall time.

**Decision.** Add the exact root solver as an opt-in hook. It eliminates the measured errors in this narrow race phase. Its match-level contribution was too infrequent to move these two series. Retain the rich positional evaluator and 200-iteration MCTS for the rest of play. Replay the frozen suite with `uv run --project mcts --locked python -m mcts.experiments.replay_bearoff`.

## E6. Improve contact play with a GNU Backgammon reference

**Question.** Does a better contact leaf value help the 200-iteration MCTS win more games against the same Rich greedy opponent?

**Reference.** Used GNU Backgammon via `gnubg==1.1.0a17`, engine revision `09f0d12d7addf4e83bb09aead8e99949bf96193a`. All evaluations used a one-point match with a centered cube at 1, match score 0–0, cubeless evaluation and zero noise. The opening position ID and the 3–1 recommendation (`8/5 6/5`) checked board and roller orientation. On 100 freshly rolled fixtures, GNU's move list and OpenSpiel agreed on the complete-turn successor layouts. The remaining 20 were already in the second part of a double, so the reference scored the legal continuations from OpenSpiel. [GNU Backgammon package](https://pypi.org/project/gnubg/) · [GNU Backgammon manual](https://www.gnu.org/s/gnubg/manual/gnubg.pdf#page=65)

**Hypotheses.** Compared the existing rich heuristic, a ridge fit, a small neural network, and a blend of 60% network plus 40% existing evaluation. The learned variants test whether approximating GNU's positional judgment improves the MCTS leaf value. The blend tests whether retaining part of the existing heuristic helps in full games. Ridge used L2 penalty 2.

**Data generation.** Ran 1,550 Rich greedy self-play games in OpenSpiel with seed generator `97883533`. Each decision had an 18% chance of choosing a uniformly random legal action to broaden the position sample. Retained contact boards before the roll, with each side's points counted from its own bear-off and the player on roll stored second. GNU Backgammon supplied the static 0-ply win probability for that player. Deduplicating and sorting these boards produced 89,213 labelled examples. [Data generator](experiments/collect_contact_data.py)

**Features and training.** The 202 inputs comprise four checker-count features per point and player, plus pip count, bar count, borne-off count, closed home points and rearmost occupied distance for each side. The network has layers `202 → 96 → 48 → 1`, hidden ReLUs and a tanh output on the `2p - 1` scale used by MCTS. Training minimizes binary cross-entropy against the GNU probabilities. Used Adam for 30 epochs with batches of 512, starting at learning rate 0.0015 and decreasing it linearly. Random seed `16684035` fixed the shuffle and initialization. Fitted on 84,213 boards and selected the checkpoint with the lowest RMSE on the other 5,000. Epoch 30 won with 2.90 pp RMSE on the probability scale. The original run used NumPy 2.5.4. [Trainer](experiments/train_contact_model.py) · [Shared feature encoding](contact_evaluation.py)

**Contact check.** Selected one contact decision per Rich greedy source game, with a different seed generator (`88400731`). Each decision had at least two distinct layouts after legal actions that finished the turn. GNU evaluated each resulting layout at 2 ply. For a nonterminal move the reference score was one minus the next roller's GNU win probability. A finished game used its exact result. Mean missed win probability is the gap between GNU's best legal score and the score of the move MCTS chose.

| Leaf evaluation in contact | Mean missed win probability on 120 positions | Within 0.10 pp of GNU's best | Mean miss on 114 fixtures with unseen successors |
|---|---:|---:|---:|
| Existing rich heuristic | 1.71 pp | 57/120 | 1.67 pp |
| Ridge fit | 1.37 pp | 63/120 | 1.38 pp |
| Neural network | 0.52 pp | 76/120 | 0.53 pp |
| 60% network + 40% rich | 0.60 pp | 76/120 | 0.59 pp |

For 114 fixtures, every nonterminal layout after a candidate action was absent from the teacher data. Four starting layouts in that subset appeared in the training split. The filter applies to the immediate successors. The neural network came closest to GNU's choices in this suite. The blend won the most full games in the screen.

**Paired games.** Every arm faced Rich greedy using the original evaluator. All MCTS arms used 200 iterations per decision, with the same UCT constant and exact bear-off hook. Only the contact leaf evaluation changed. Each dice seed was used twice with seats swapped and was shared by all arms in that series. The opponent's tie-break seed and the search seed were fixed within each pair. The runner checked that every selected action was legal and left the input state unchanged.

| Leaf evaluation in contact | G0 screen | G1 confirmation | G2 replication | G1 + G2 |
|---|---:|---:|---:|---:|
| Existing rich heuristic | 30/64 | 59/128 | 69/128 | 128/256 |
| Ridge fit | 28/64 | | | |
| Neural network | 39/64 | | | |
| 60% network + 40% rich | 42/64 | 86/128 | 80/128 | 166/256 |

Froze the blend after G0 and ran G1 and G2 without further tuning. G1 gained 45 wins and lost 18 on matching dice and seats, for a difference of +21.09 pp. G2 gained 30 and lost 19, for +8.59 pp. Across both fresh series, win rate rose from 50.00% to 64.84%. The difference was **+14.84 pp** (paired 95% bootstrap interval **+6.64 to +23.05 pp**, RNG seed `20261215`). The estimate is for this fixed opponent. Each arm played 256 confirmation games. In the locked environment (NumPy 2.5.5) the integrated evaluator reproduced all 120 contact decisions and both arms reproduced all 512 confirmatory game outcomes.

**Decision.** Use the 60/40 blend for contact leaves. It adds 38 wins across the two fresh series. The race evaluator and exact bear-off hook still handle their respective positions. The planner uses frozen weights and NumPy at runtime. GNU Backgammon was used offline for labels and reference scores. [Contact evaluator](contact_evaluation.py) · [Frozen weights](contact_weights.npz)

### Reproduce the contact weights

Run from the repository root with uv and Python 3.12. The `contact-training` dependency group installs the locked versions of OpenSpiel, GNU Backgammon and NumPy. The first command generates the labelled data from the fixed game seeds. The second trains the network with one OpenBLAS thread and selects the checkpoint. Both write to the temporary directory created below.

```sh
repro_dir="$(mktemp -d)"
uv run --project mcts --locked --group contact-training python -m mcts.experiments.collect_contact_data \
  --output "$repro_dir/teacher.npz"
OPENBLAS_NUM_THREADS=1 uv run --project mcts --locked --group contact-training \
  python -m mcts.experiments.train_contact_model --data "$repro_dir/teacher.npz" \
  --output "$repro_dir/contact_weights.npz"
cmp mcts/contact_weights.npz "$repro_dir/contact_weights.npz"
```

The two scripts should report **89,213 labelled boards** and **epoch 30 with 2.9014 pp validation RMSE**. The weight archive reproduced byte for byte on Linux x86-64 with Python 3.12.12 and locked NumPy 2.5.5. Its SHA-256 is `b8bea760b6ab9c83d76670aecbac16fe6329bdb7c0819b5f661c192bcc9685c4`. The byte comparison is for that environment. Different BLAS builds can change floating-point results.

### Replay the contact check and paired matches

Run the replay on the [120 frozen positions](experiments/contact_positions.json) from the E6 contact check. Each fixture stores the planner seed and serialized OpenSpiel state. The runner compares the heuristic and shipped configurations and independently checks the legal afterstates with GNU when the last action was a roll.

```sh
uv run --project mcts --locked --group contact-training python -m mcts.experiments.replay_contact --check \
  --output /tmp/mcts-contact.json
```

The expected result is 100 matching legal-afterstate sets and mean missed win probability of 1.71 pp for the heuristic and 0.60 pp for the contact model. The JSON contains all legal action scores and the move each configuration chose. To check for overlap with the training data, pass `--teacher "$repro_dir/teacher.npz"` from the weight reproduction above. The replay should find 114 fixtures with unseen successors, with a mean miss of 1.67 pp and 0.59 pp respectively. Use `--check` to enforce the fixture counts and the published mean-miss limits of 1.73 pp and 0.62 pp.

Run the paired matches against Rich greedy with the fixed seed series below. The JSON records the Git commit when available, source and weight hashes, game settings, agent configurations and dependency versions. Each game records the dice and agent seeds, seats, outcome and planner CPU nanoseconds for decisions with multiple legal moves. Each configuration sees the same dice seed and swaps sides. The pooled result uses a percentile bootstrap with whole dice pairs as the resampling unit.

```sh
uv run --project mcts --locked --extra contact-model python -m mcts.experiments.compare_mcts \
  --series G1 G2 --output /tmp/mcts-confirmation.json

uv run --project mcts --locked python -m mcts.experiments.replay_bearoff
```

The runner saves a checkpoint after both configurations finish a dice pair. Add `--resume` to the same command to continue from that checkpoint. Resume checks the recorded configuration and source snapshot before reusing completed pairs. Use a fresh output path to repeat a completed run.

The expected match result is 128/256 wins for the heuristic and 166/256 for the contact model. Use `--series G0` to replay the same two configurations on the screening pairs. The ridge and pure-network screening results are recorded in the tables. The bear-off replay should report 64/64 optimal choices for the exact solver.

## E7. Compare search with greedy play using the same evaluator

**Question.** Does 200-simulation MCTS win more often than one-step greedy play when both use the same contact evaluator?

**Control.** The reviewer ran both agents against the same Rich greedy opponent in OpenSpiel with win/loss scoring. Both tested agents used the 60/40 contact evaluator and the same exact bear-off solver. The greedy control maximized the evaluation of the immediate successor for each legal OpenSpiel action, using the terminal result when the action ended the game. It shuffled legal actions with the fixed agent seed before breaking ties. The budget for the MCTS arm stayed at 200 simulations per decision.

**Paired design.** Reused G1 and G2, then ran G3 on 128 new dice pairs. Each arm played two games per pair with seats swapped. Fresh agents received the same per-agent seeds for each game in a pair. The G3 dice seeds were distinct from G0–G2. Intervals use 10,000 bootstrap resamples of whole dice pairs with seed `20261215`. The table compares each agent's results against Rich greedy.

| Series | MCTS with contact model | Greedy with same evaluator | MCTS minus greedy | Paired 95% interval |
|---|---:|---:|---:|---:|
| G1 | 86/128 | 90/128 | −3.12 pp | [−14.06, +7.81] pp |
| G2 | 80/128 | 93/128 | −10.16 pp | [−21.09, 0.00] pp |
| G1 + G2 | 166/256 | 183/256 | −6.64 pp | [−14.45, +0.78] pp |
| G3, fresh | 160/256 | 163/256 | −1.17 pp | [−8.20, +6.25] pp |

The review measured CPU time on G3 for decisions with multiple legal actions. On an Intel Core i5-11400H with five worker processes, median and P95 times were 7.52 and 13.55 ms for MCTS and 0.84 and 3.23 ms for greedy. Each agent reached its own positions. These timings describe the games in that run.

**Interpretation.** E6 measured the effect of replacing the leaf evaluator at a fixed search budget. In E7 the fresh-series interval includes both an advantage and a disadvantage for MCTS using the same evaluator as greedy. A win-rate benefit from search at this budget remains undetermined for this opponent. Keep the 200-simulation configuration as the MCTS baseline.

Reproduce the game outcomes with the match runner's search comparison. The JSON includes each dice seed, agent seed, seat and result.

```sh
OPENBLAS_NUM_THREADS=1 uv run --project mcts --locked --extra contact-model \
  python -m mcts.experiments.compare_mcts --compare-search --series G1 G2 G3 \
  --workers 5 --output /tmp/mcts-search-control.json
```

## Candidate for the next experiment

Build a fixed suite of contact positions where plausible checker plays have different exposure to a hit after the opponent rolls. Enumerate opponent dice and record both whether a hit is available and whether the fixed opponent policy takes it. Use this to separate errors in the position score from errors in the search through opponent replies. Confirm any proposed change against the same Rich greedy comparator on fresh paired seeds.

For each new run, append the question, reference version, one change or clearly named bundle, opponent, budget and timing, seed series, outcomes and uncertainty, and a decision. Keep exploratory and confirmatory results distinct.

## Reproducing and citing the current configuration

```python
from expectimax_backend.openspiel_bot import OpenSpielBot
from mcts.mcts_planner import make_openspiel_mcts

bot = OpenSpielBot(make_openspiel_mcts(seed=42))
```

Use `uv run --project mcts --locked --extra contact-model` from the repository root. For the E6 control, call `make_openspiel_mcts(variant="heuristic", seed=42)`. Create a fresh state for each game and pass the two bots and the recorded dice seed to `pyspiel.evaluate_bots(state, bots, dice_seed)`. Swap the bots and recreate them with the same per-agent seeds for the second game.

The initial random-rollout `mcts.py` snapshot had SHA-256 `27dd708053e19a27b7fcbd91cdc5bde52c3e0728b408208e97de342c8abff295`. The rich-leaf `mcts.py` snapshot for E3–E4 is `6ec6e1ea5dc09fba35a6937793888a7b6349b6e6e3cb2a612d3d6d426e4cd290` and `backgammon_evaluation.py` is `d20d16051d1305d46552b2967ffed8f2d90785804d24a2544cba59873c610c4d`. The shared protocol and OpenSpiel adapter first appeared in project commit `a5adf4b` and now live in `expectimax_backend`. The E5 snapshots are `9075bd92c1b6b05115f5e9507e3bfb38a05b26061c1ae03c414f5f9e200b7c03` for `mcts.py` and `8d64018bf857a85310f7cc1d4f81bf743b435cc57a390a22fe89ff55ee5b2143` for `bearoff.py`.

E0–E4 document historical prototypes. Their settings and recorded outcomes are preserved here. The maintained replay commands above cover the integrated bear-off solver, the current MCTS configurations and the greedy search control.

## Appendix. Paired game outcomes

Each token records two games in seat order. `WL` means the candidate won as player 0 and lost as player 1. `W`, `L`, and `D` denote wins, losses, and draws. Tokens follow generator order within the named series. Short tests use the first indicated pairs of that series. Timings and exploratory subvariants are summarized above.

<details>
<summary>Paired outcomes for the main comparisons</summary>

```text
series variant                          wins   paired outcomes
D   random-64-vs-uniform            49/64  WL WW WW WW WW LW WW WW LW WW WW WW WL WW WL WL WL WL WL WW WL LW WW LW WW WW WW WL LW LW WW WW
D   random-200-vs-uniform           63/64  WW WW WW WW WW WW WW WW WW WW WW LW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW
D   random-64-vs-basic               0/64  LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL
D   random-200-vs-basic              2/64  LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL LL WL LL LL LW LL LL LL LL LL LL LL LL
D   native-200-vs-basic              3/32  WL LW LL LL LL LL LL LL LW LL LL LL LL LL LL LL
D   basic-greedy-vs-uniform         64/64  WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW
D   simple-leaf-200-vs-basic        34/64  WL WW WW WL WW LW LL LL LL WL LW LL WW LW LL WL LL WW LW LW WW LL WL LW WW WL LW WL WW WW LW WL
D   simple-leaf-800-vs-basic        25/48  WL WW LW WW LW LW WL WW LL LL LW WW LW WW LL LL WL LW LL LW WL LW WW WL
D   greedy-reply-128-vs-basic       40/64  WW LL WW WL WW WW LW WW LW LL LW LL LW WW WL WL WL LW WW WW WW LW WL LW LW WW WL WL LW LW LW WW
D   shortlist-200-vs-basic          32/64  WL LL LW WL LW LW LL WW LL LL LL LW WW WW LL LL WL LW LW LW WL LW LW WW LW WL WW WL WL WW LW WW
D   shortlist-reply-200-vs-basic    39/64  WL WW LL WL LL LW WL WW WW LW WW WL LW WW LW WL WW LW LW WL LL LW WW LW WL LW WW WL WL WW WW WL
D   puct-mean-vs-rich-greedy        40/64  WW WW WW WL LW LW WW LW WW WL LL WL WW WW WL LW WW LL WL LL WW LW WW LL WL WL LW LW WL LW WW WW
D   puct-visits-vs-rich-greedy      31/64  WL WW LW WW LW WW LL WW WW WW WL LW LW WL LW LL WW WL LL LL WL LL WL LL WL WW LL LL WL LL LL WW
D   stratified-reply-vs-rich-greedy 41/64  WL WW LW LW WW WW WL WW WL WW LW WL LW WW LW LL WW LW WW LW WW WW WW LL WL LL LW LW LL LW WW WW
D   rich-greedy-vs-basic            46/64  WW WW WW WL LW WW WL WW LL WW LW LW WW WW LW WL WW LL WW WW WW WW WW LL WL WW LW LW LW LW WW WW
D   rich-leaf-200-vs-basic          48/64  WW WW WW WW LW LW LL LW LW LW WW LW LW WW WW WW WL WW WW WW LW LW WL LW WL LW WW WW WW WW WW WW
D   rich-uct-200-vs-rich-greedy     22/64  LL WL LW LL LW LW WL LL LW LL WW WL LW WL LL WL LL LL WL LW LL LL WL LW LL WL LL LL WL WW LW WL
D   sparse-common-vs-rich-greedy    44/64  LW LW LL WW WW WW WW WL WL WW LL WW WW WL WW WW WL WL LL WL WW WW WW WL WW WL LL WW WW LL WW WW
D   sparse-independent-vs-rich      33/64  LL LW LW WL LW WW WL WW LW WL WL WL LW WW WW LL LW WL WL WL WL WW LW LW LL LL LL WW LW LW LW LW
D+  sparse-common-vs-rich-greedy    31/64  LW WL WW LL WW WW LW WL LW LW LL LL WL LW LL WW LL LW LL LW WL WW LL WW WW LW LL WW WW LL LL LW
D   rich-raw-mean-vs-rich-greedy    24/64  LL WL LW LL LL LW WL LL LW LW WW WL LW WL LL WL WL LL WL LW WL LL WL LW LL WL LW LL WL LW LW WL
D   all-roll-reply-vs-rich-greedy   36/64  WL WW LW WL LW LW LL WW WW LL LL WW LW WW LW LW WL WL LW LL WW WW LW LL LW LW LW LW WL LW WW WW
H1  rich-uct-200-vs-basic           68/96  WW WL WW WW WL LW LW LW WW WW WW WW WL WW WW WL WW LW WW WL LL WW WL WW WL WL WL WW WL WW LW LW LL WW LW WL LW WL WL WW WW LW WW WW WL WW WL WW
H2  rich-uct-200-vs-pips            64/64  WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW WW
H3  rich-uct-200-vs-rich-greedy     65/128 LW WW LW LL LL WW WL LL WW LL WW LW LL WL WL WL WL WL LW WL WW WW LW WW WL WL LW WL LW LW WL WL LL WW WW LW WL LL WL WL WL WL LL LW LW WL LW WL LW WL WL WW LW WL LW LL WW LL LW WL LW LW LW LW
H3  rich-uct-1000-vs-rich-greedy    76/128 LW LL LW LW LL WW WW WW LW WL WL LL WL LW WW WL WL WW LW WW WW WL WW WW WL WL LW WW WL LL LW WW WW LL WW LL WL LL WL WL LL WL WL LW LW WW WW WL LW WL WW LW LW WW WW WL WL LW WW WW WW WL LL LW
H3  puct-mean-vs-rich-greedy        62/128 LW LL LW WL WL LL WW WL LW WL WW LW LW LL LW LL WW WL WL WL LL LL WW WW LL WW LL LL LL LW WW WL LW WW WW LW LL WW WL WL LW WL LW LW LW WL LW WL LW LW LL LW LW WW LW WL LL LW LW WW LL WL WW LL
H3  all-roll-reply-vs-rich-greedy   33/64  LW WW LW LW LL LL WW LW LW WL WW LW LW LL WL WL WL WL WW WW WL LL WW LL WL LW WL WL WW LL LW WL
H3  sparse-common-vs-rich-greedy    76/128 LL WL WW LW LL WL WL WL WW WL WL WW WL WL WL WW WW WL WW WW WL WW WL WL LL LW WW WL LW LW LW WL WW LW WW LL WW LW WW LL LW WL LW WW LW WL LW WL LW WL WL WL LW WW WW LW LL WL WL WW WW LL WW WL
H4  rich-uct-200-vs-rich-greedy     43/64  WW LL WW WL WW LW WL WW WW LW LW WW WW LL LW WW WW WL LW LW WW WW LW WL WL WL WW LL LW WW LW WW
H4  rich-uct-1000-vs-rich-greedy    39/64  LL WL WL WW WW WL LL LW LW LW WL WW WW LW WL LL LW WW WW WW WW WW LW WL LL WL WL WW LW WL WW WL
H5  rich-uct-200-vs-rich-greedy     33/64  LW WW LW LL LW WL LL LL LL LW LL LW WL WW WW LL LW WW LW WL WW WW LW LW LL WW WW LL LW WW LW WL
H5  stratified-reply-vs-rich-greedy 28/64  LW LW WW WL LL LL LL LL LL WL WW WL LW LW WL LL LW WW WW LW WL WL LW LL WL WW LL LL LW WL LW WL
H3  rich-uct-200-exact-vs-rich      65/128 LW WW LW LL LL WW WL LL WW LL WW LW LL WL WL WL WL WL LW WL WW WW LW WW WL WL LW WL LW LW WL WL LL WW WW LW WL LL WL WL WL WL LL LW LW WL LW WL LW WL WL WW LW WL LW LL WW LL LW WL LW LW LW LW
H4  rich-uct-200-exact-vs-rich      43/64  WW LL WW WL WW LW WL WW WW LW LW WW WW LL LW WW WW WL LW LW WW WW LW WL WL WL WW LL LW WW LW WW
G0  rich-contact-200-vs-rich        30/64 LW WL LL WL LW LL LL WL LW WL LL WW WL WL WW LL LW LW LL LW WL WL LW WW WW LW LW WL WL LL WL WW
G0  gnu-ridge-200-vs-rich           28/64 LL LL WW LL LW LL LW LL LW WW WW LL WL WL LW WL WW LW LL LL WL WL LW LW WL LW LW WL LW WL LW LW
G0  gnu-neural-200-vs-rich          39/64 LL WW WW LW LW WW WW LL WW LW WW LW LW LL WW WL LW LW WW LW WW LW WW LL WW LW LW WL WL LL WL WW
G0  gnu-blend-200-vs-rich           42/64 LW WW WW WL LL WL LW WW WL WL LL WW WW WL WW WL WW LL WL LL WW WW LL LW WW WW WW WW WW WL WW LW
G1  rich-contact-200-vs-rich       59/128 LL LL WW LW LL LW LW WW WL LW LL LL LW WW LL LW LW LW LL WL LL WL LW LW WL WL WL WW LL LW WW WL LL LW LL LW WW WW LL LL WW LW LW LW LL WW WL LW LW WL LW WL WW WW WL WW LL WL LL WL WL LL WL WL
G1  gnu-blend-200-vs-rich          86/128 WW LW LW LW WW LW WW WW WW WW WW WL WW LW WL WW LW LL LL WL WL LL LW WW LL WW WL WW WW WW WW LL WL WW LW WL LW WL LW WW LW WW WL LW WW WW WW LL WW WW WW LW LW LL WL WW WL WW WW WW LW WW LL WW
G2  rich-contact-200-vs-rich       69/128 WW LW WL LW LW WW WL WL LL LW LW WW LW WL LW WW LL LW LL WW LL LW WW WL WL WL WL LL WL WW LW LW LL WL LW LL WW WW LL LW WW WL WW WW WW WW LW LW LL WL WW WL LL WL LW WL WL WL WW LL WL WL WL WL
G2  gnu-blend-200-vs-rich          80/128 WW LW WL LL LW WW WW WW LL WW LW WL WW WL WW WW WL LL LW WL WW WW WW WW WL WL LL WW WL WL LW LW LL WW WL WW WW WL LL WW WW LW WL LL LW WL WW LL WW WW WW WL WL LW LL WL WW LL WL WL WW WW WL WW
G1  gnu-blend-greedy-vs-rich       90/128 WL LW LW WW WW LW WW WL WL WW LW WL LL WW WW WW LW LW WW WW WL WW LL LW WW WW WW WW LL WW WW WW WL WW LL LW LW WL WW WL WW WW LW LW WW WW WW LW WW WW LW LL LW WW WW WL LL WW WW LW WW WW LW WL
G2  gnu-blend-greedy-vs-rich       93/128 WW LW WL LL WW WL WW WW WW WW WW WW WW LW WW WW WL WL WL WW WL WW WL WW LW WL LL LL WW WW WW LL WW WL LW WW WW WL WW LW WW WW WW LL WW WL WL WW WL WW WL WL WL WW WW WL WW WW WL WL WW WL WW WW
G3  gnu-blend-200-vs-rich          160/256 WL WL WL WW WL LW LL LW WL LW WW WW LW WL WW WL LL WL WL WL WW LL LW LW WL WW WL LW WL WL LL WW LW LW WW WW WW WL WW LL LW WW LL WW WL WW WW WL WL WW WW LL WW WW WL WL WL WL LW WL WW LL LW LW WW LW LL LL LL WW WW WW WW LW WW LL LW WL LW WW LW WL WW WL WW WW WW LL WW WL WL LW WW WW LW WW LW WL WL WL WW LW LW WL WW WW WW LL WW LL WW LW LW LL WL WL LW WW WW WW LW WL WW WW LW WW WL WW
G3  gnu-blend-greedy-vs-rich       163/256 LL WW LL WL WL LW LL WW WW WW WW WW LW LL WW WW LL WW LL LW WW WW WW LW LL WL WW WW WL WL WL WW LW LW WW WW WW WW WL LL WL WL LL LL WL WW WL WL WW WW LW WW WL WL WL LL WL WW LW LW WW LW WW WW LW LW LW LW LL WL WW WW LW WW WW LW WW WL WW LW LW WW WW WL LL LW WW WW WW WW LL LW WW WW WW WL WW LW WW WL LW WW LL WL LW WL LL LL WL LL LW LW WL WW LL WW LW WW LW WL WW WL WW WW WW WW WW WL
```

</details>
