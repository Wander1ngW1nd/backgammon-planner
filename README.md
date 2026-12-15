# Backgammon Planner

Run the commands below from the repository root. Each platform builds the C++ backend locally and uses the same checkpoint.

## Linux

Use CPython 3.12 with `venv` and matching development headers, plus a C++20 compiler.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install setuptools 'open-spiel==2.0.2'
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.1'
.venv/bin/python -m expectimax_backend.build
.venv/bin/python -m epistmax_planer --play
```

## macOS (Apple Silicon)

Use macOS 14 or newer and an ARM64 installation of CPython 3.12. Install the Xcode Command Line Tools with `xcode-select --install`.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install setuptools 'open-spiel==2.0.2' 'torch==2.14.1'
.venv/bin/python -m expectimax_backend.build
.venv/bin/python -m epistmax_planer --play
```

On an Intel Mac, use the Linux instructions in an x86-64 Linux VM. The pinned dependencies do not publish Intel macOS wheels. See the [OpenSpiel wheels](https://pypi.org/project/open-spiel/2.0.2/#files) and [PyTorch wheels](https://pypi.org/project/torch/2.14.1/#files).

## Windows (x64)

Install 64-bit CPython 3.12 and the [Visual Studio C++ Build Tools](https://learn.microsoft.com/en-us/cpp/build/building-on-the-command-line) with the Desktop development with C++ workload. Run the following in the **x64 Native Tools Command Prompt for Visual Studio**.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install setuptools "open-spiel==2.0.2"
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.1"
set DISTUTILS_USE_SDK=1
.venv\Scripts\python.exe -m expectimax_backend.build
.venv\Scripts\python.exe -m epistmax_planer --play
```

## Game controls

You play as O. Enter the number next to a legal move, or enter `q` to quit. The planner loads `expectimax_backend/epistmax_model.pt` by default.

Omit `--play` to run a match between bots. Use `--depth 1` to search one additional full turn, `--seed 42` to reproduce the dice sequence, or `--model PATH` to load a different checkpoint.
