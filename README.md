# Planning agents for backgammon

We compare Expectiminimax and Monte Carlo tree search (MCTS) in cubeless backgammon. The [shared backend](backgammon-backend/README.md) uses OpenSpiel for move legality and scoring. We evaluate individual moves against GNU Backgammon and play mirrored games to measure wins and points.

## Project materials

- [Final report (PDF)](report/report.pdf) · [LaTeX source](report/report.tex)
- [Expectimax slides (LaTeX)](slides/)
- [Evaluation results and reproducibility notes](EVAL.md)

## Getting started

Run all commands from the repository root. Start with **one** of the sections below. The first two use the locked MCTS environment and need no compiler or PyTorch.

## Play MCTS against Greedy

With uv and Python 3.12 on Linux or macOS, run two games and swap seats.

```sh
export PYTHONPATH="$PWD/backgammon-backend:$PWD"
uv run --project mcts --locked --extra contact-model python -m bgbackend.tournament mcts greedy -m adapters -n 2 -s 42
```

To launch the graphical interface, run `uv run --project mcts --locked --extra contact-model python -m bgbackend.gui -m adapters`. The default team agent (`mcts`) uses Hybrid, a blend of a contact network and a hand-built evaluator, with an exact solver for small bear-offs. See [MCTS](mcts/README.md) for the search, standalone API and training instructions. The separate `os_mcts` baseline uses OpenSpiel's UCT implementation.

## Verify the archived results

```sh
uv run --project mcts --locked --group contact-training python -m results.reproduce
```

This checks all 41,000 saved decisions against the stored GNU two-ply scores, recomputes phase statistics, and verifies all 44 match summaries and Elo from 6,220 games. It prints paired bootstrap intervals and leaves the archive intact. See [evaluation notes](EVAL.md) for inputs, configuration differences and limitations. The exact historical neural tournament depth schedule is unavailable.

## Build and test the full project on Linux

Use CPython 3.12 with development headers, uv and a C++20 compiler. The commands below use the CPU build of PyTorch and a separate environment for the full project. This keeps the native dependencies installed when running the lighter commands above.

```sh
export PYTHONPATH="$PWD/backgammon-backend:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --project mcts --locked --extra contact-model --group contact-training
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.1' setuptools
uv pip install --python .venv/bin/python 'pytest==9.2.0'
source .venv/bin/activate
python -m expectimax_backend.build
python -m pytest -q adapters/tests backgammon-backend/tests mcts/tests position_quality
python evaluate.py --quick
python -m bgbackend.tournament 'expectimax:leaf=network,max_evals=500' 'mcts:max_evals=500' -m adapters -n 2 -s 42
```

The quick check plays four games without loading the large network. The last command tests the two released tournament agents together. `expectimax:leaf=network` uses the benchmark checkpoint [model.pt](expectimax_backend/model.pt). `expectimax:leaf=heuristic` uses the shared heuristic. The large network's training code is unavailable in this repository. We provide its trained weights and inference code.

## Run new experiments

Use the activated Linux environment above. These studies can take hours. The matrix runner resumes from completed positions in the chosen directory. Use a fresh directory when changing the code or parameters.

```sh
python -m position_quality.matrix runs/matrix --workers 4
python -m position_quality.phase_study --decisions runs/matrix/matrix21/decisions.csv --output runs/phases
python evaluate.py --mode compute --games 200 --workers 4 --seed 0
python evaluate.py --mode time --games 48 --workers 1 --seed 0
```

The first two commands use the frozen positions and GNU scores. For an independent check, regenerate them with the commands below. New tournament runs each get their own directory under `runs/`. For full studies, supply an even number of games per pairing. Before play begins, each run records the planned matchups, seeds, depth schedule, budget policy, package versions and neural checkpoint hash in `config.json`. The current roster and turn budgets differ from the archived experiments.

```sh
mkdir -p runs/reference
python -m position_quality.positions runs/reference/positions.jsonl
python -m position_quality.reference runs/reference/positions.jsonl runs/reference/gnu2.jsonl --ply 2 --workers 4
```

## Standalone Expectiminimax demo

On Linux, use the activated full environment. The following command loads the experimental checkpoint explicitly.

```sh
python -m epistmax_planer --model expectimax_backend/model.pt --depth 1 --play
```

### macOS (Apple Silicon)

Use macOS 14 or newer and an ARM64 installation of CPython 3.12. Install the Xcode Command Line Tools with `xcode-select --install`.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install setuptools 'open-spiel==2.0.2' 'torch==2.14.1'
.venv/bin/python -m expectimax_backend.build
.venv/bin/python -m epistmax_planer --model expectimax_backend/model.pt --depth 1 --play
```

On an Intel Mac, use the Linux instructions in an x86-64 Linux VM. The pinned dependencies do not publish Intel macOS wheels. See the [OpenSpiel wheels](https://pypi.org/project/open-spiel/2.0.2/#files) and [PyTorch wheels](https://pypi.org/project/torch/2.14.1/#files).

### Windows (x64)

Install 64-bit CPython 3.12 and the [Visual Studio C++ Build Tools](https://learn.microsoft.com/en-us/cpp/build/building-on-the-command-line) with the Desktop development with C++ workload. Run the following in the **x64 Native Tools Command Prompt for Visual Studio**.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install setuptools "open-spiel==2.0.2"
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.1"
set DISTUTILS_USE_SDK=1
.venv\Scripts\python.exe -m expectimax_backend.build
.venv\Scripts\python.exe -m epistmax_planer --model expectimax_backend/model.pt --depth 1 --play
```

### Game controls

You play as O. Enter the number next to a legal move, or enter `q` to quit. Without an explicit checkpoint the standalone demo loads a different file, `expectimax_backend/epistmax_model.pt` by default.

Omit `--play` to run a match between bots. Use `--depth 1` to search one additional full turn, `--seed 42` to reproduce the dice sequence, or `--model PATH` to load a different checkpoint.
