# Backgammon MCTS

From the repository root, use uv with Python 3.12 to play two seat-swapped games per configuration against a fixed greedy opponent. The command runs both the heuristic baseline and the shipped contact model.

```sh
uv run --project mcts --locked --extra contact-model python -m mcts.experiments.compare_mcts
```

The `heuristic` configuration uses the hand-built board score throughout. The `contact-model` configuration blends 60% of a small GNU-trained value network with 40% of the hand-built score in contact positions. In a separated race it uses the hand-built race score. Both configurations use the exact solver for eligible races with one to four home-board checkers per player.

When a decision needs search, standalone MCTS starts a new tree and runs 200 simulations. UCT balances the mean value of explored moves with an exploration bonus. Chance nodes sample dice according to their probabilities in the backend. A new leaf sends its estimated value back up the path. Terminal leaves return the game result. The root chooses the most visited move, with cumulative value breaking ties. OpenSpiel can represent one double as two successive checker-play decisions.

### Use the planner from Python

Run this with the same uv environment. The example applies a legal opening roll before asking the planner for a checker action.

```python
import pyspiel

from expectimax_backend.openspiel_bot import OpenSpielBot
from mcts.mcts_planner import make_openspiel_mcts

game = pyspiel.load_game("backgammon(scoring_type=winloss_scoring)")
state = game.new_initial_state()
state.apply_action(state.chance_outcomes()[0][0])

planner = make_openspiel_mcts(seed=42)
bot = OpenSpielBot(planner)
action = bot.step(state)
print(state.action_to_string(state.current_player(), action))
```

Both planners use the shared [`Planner.step` and `GameState` protocols](../expectimax_backend/planner_api.py). Call `step(state)` after the roll to get a legal action ID without changing the state. Apply the action in your game loop. Use `make_openspiel_mcts(variant="heuristic", seed=42)` for the heuristic OpenSpiel configuration. For a different backend, implement the state protocol and instantiate `mcts.MCTSPlanner` with your own `leaf_evaluator`. It returns a finite number from −1 to +1 from the requested player's perspective.

To compare two planners in OpenSpiel, wrap each in `OpenSpielBot` and pass both to `pyspiel.evaluate_bots` with a fresh game state and a dice seed. For the paired game, recreate both planners with their original agent seeds, swap the bots and reuse the dice seed.

### Run MCTS with the shared tournament backend

The `mcts.mcts_agent` module registers `mcts` with `bgbackend`. Its `choose(state, roll)` returns one legal full-turn successor, including both decisions when OpenSpiel splits a double.

The shared backend is included in this repository. The command below uses the standalone agent with 200 simulations per decision. To set a turn budget, use `-m adapters` instead of `-m mcts.mcts_agent` and specify e.g. `mcts:max_evals=500`. On doubles the tournament adapter reserves half of the turn budget for the second decision, which can also use any remaining first-decision budget. The exact solver does not count towards the simulation limit. See [evaluation notes](../EVAL.md) for the historical tournament behavior.

```sh
backend_dir="$PWD/backgammon-backend"
PYTHONPATH="$backend_dir:$PWD" uv run --project mcts --locked --extra contact-model \
  python -m bgbackend.tournament mcts greedy -m mcts.mcts_agent -n 16 -j 2 -s 42
```

Use `mcts:variant=heuristic` for the heuristic MCTS baseline. The shared runner reports win rate and `full_scoring` points. MCTS still optimizes wins. To run the adapter tests, keep the same `PYTHONPATH` and run `uv run --project mcts --locked --extra contact-model python -m unittest mcts.tests.test_mcts_agent`.

### Reproduce the MCTS results

```sh
uv run --project mcts --locked --extra contact-model python -m mcts.experiments.compare_mcts \
  --series G1 G2 --output /tmp/mcts-confirmation.json
```

The confirmation reuses the recorded dice and agent seeds, swaps seats for each dice seed, and reports paired win rates. The JSON includes the run configuration, hashes, seeds, outcomes and per-decision CPU timings. The runner saves completed pairs during the run. Repeat the command with `--resume` to continue an interrupted run. The game uses win/loss scoring with no doubling cube. [Experiment log, fixed contact and bear-off checks, and weight reproduction](EXPERIMENTS.md).

For a direct OpenSpiel comparison by wins, run both agents with `winloss_scoring` and record their configurations. The separate Expectimax CLI uses `full_scoring`. Expectimax's native search still values future terminal positions by points when additional turns are searched.

Run the MCTS regression tests with `uv run --project mcts --locked --extra contact-model python -m unittest discover -s mcts/tests -t .`. The [CI workflow](../.github/workflows/mcts-checks.yml) also checks the frozen contact and bear-off fixtures.
