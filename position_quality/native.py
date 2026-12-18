"""Common native search timing. Corpus preparation and reference lookup are separate."""

import argparse
import csv
import hashlib
import random
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import bgbackend as bg

from epistmax_planer import _position
from mcts.contact_evaluation import _weights

from .positions import key, restore
from .reference import read
from .run import VALUES, model

ROOT = Path(__file__).parent
BUDGETS = (50, 100, 200, 500, 1000, 2000, 5000)


def configs(mode, kind):
    if mode == "baseline":
        yield "random", "random", "pip", 0, 200, False
        yield "rollout", "rollout", "pip", 0, 200, False
        for v in VALUES:
            yield "greedy-" + v, "full", v, 0, 200, False
            yield "expect1-" + v, "full", v, 1, 200, False
            yield "star2-d1-" + v, "star2", v, 1, 200, False
            yield "mcts-" + v, "uct", v, 0, 200, False
    elif mode == "sweep":
        for n in BUDGETS:
            for merged in (False, True):
                yield f"uct{21 if merged else 36}-{kind}-{n}", "uct", kind, 0, n, merged
    else:
        yield "star2-d2-" + kind, "star2", kind, 2, 200, False


def setup():
    obj = model()
    obj.contact_weights([v.ravel().tolist() for v in _weights()])
    return obj


def prepare(row):
    state, roll = restore(row)
    bg.clear_cache()
    wall, cpu = perf_counter_ns(), process_time_ns()
    options = bg.legal_moves(state, roll)
    args = (_position(state._ps), state.turn, roll, [_position(o._ps) for o in options])
    root_cpu = (process_time_ns() - cpu) / 1e6
    root_ms = (perf_counter_ns() - wall) / 1e6
    if len(options) != row["choices"]:
        raise ValueError(row["id"])
    return args, [key(o, state.turn) for o in options], root_ms, root_cpu


def measure(rows, out, mode="baseline", kind="rich", seed=42, *, variants=None):
    obj = setup()
    if variants is None:
        variants = list(configs(mode, kind))
    # Warm up libraries, never run a deep search during warm-up.
    args, *_ = prepare(rows[0])
    obj.run(*args, "full", "net", 0, 1, [], False, rows[0]["turn"])
    with out.open("x", newline="") as dst:
        writer = None
        for row in rows:
            args, ids, root_ms, root_cpu = prepare(row)
            token = f"{seed}/{row['id']}".encode()
            local = int.from_bytes(hashlib.sha256(token).digest()[:8], "big")
            mt = random.Random(local).getstate()[1]
            order = variants.copy()
            random.Random(local).shuffle(order)
            for label, method, value, depth, n, merged in order:
                rng = mt if method in ("random", "rollout", "uct") else ()
                wall, cpu = perf_counter_ns(), process_time_ns()
                i, score, counts = obj.run(*args, method, value, depth, n, rng, merged, row["turn"])
                core_cpu = (process_time_ns() - cpu) / 1e6
                core_ms = (perf_counter_ns() - wall) / 1e6
                record = dict(
                    id=row["id"],
                    agent=label,
                    chosen=ids[i],
                    seed=local,
                    ms=round(root_ms + core_ms, 6),
                    cpu_ms=round(root_cpu + core_cpu, 6),
                    search_ms=round(core_ms, 6),
                    search_cpu_ms=round(core_cpu, 6),
                    score=score if method in ("full", "star2") else "",
                    **counts,
                )
                if writer is None:
                    writer = csv.DictWriter(dst, fieldnames=record, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(record)
            dst.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("baseline", "sweep", "depth2"), default="baseline")
    parser.add_argument("--kind", choices=VALUES, default="rich")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    measure(
        read(ROOT / "positions.jsonl")[: args.limit], args.output, args.mode, args.kind, args.seed
    )
