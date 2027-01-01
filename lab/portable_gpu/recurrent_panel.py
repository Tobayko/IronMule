"""Frozen workloads for isolated hybrid prompt lookup, never a service vote."""

from __future__ import annotations

import random
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_native_profile as trace
from . import dream_ready
from . import paired_35b as paired

VERSION = "hybrid-lookup/1"
ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    "ironmule/ggml_engine.py",
    "ironmule/ggml_memory.py",
    "ironmule/ggml_recurrent.py",
    "ironmule/speculation.py",
    "ironmule/gguf_tokenizer.py",
    "ironmule/factual_gate.py",
    "lab/portable_gpu/paired_35b.py",
    "lab/portable_gpu/dream_native_profile.py",
    "lab/portable_gpu/dream_ready.py",
    "lab/portable_gpu/recurrent_panel.py",
    "lab/portable_gpu/recurrent_worker.py",
)
# These are separate CPU experiments with fresh prompts. Do not mix with
# the service seeds, local qualification, or prior Dream training receipts.
SEEDS = {"calibration": (2045501, 2045563), "unseen": (2063009, 2063051)}
ORDERS = (("A", "B", "AA"), ("B", "A", "AA"))
COPY = {2: 0, 4: 2, 8: 4, 16: 6}
TIMED = ("copy_2", "copy_4", "copy_8", "copy_16", "mixed", "55_26", "55_55", "single", "uneven", "late")
TRAIN = ("copy_2", "55_26", "single", "uneven")
DENY = {**trace.DENY, "qualification": False, "deploy": False}


def require(ok, label):
    if not ok:
        raise ValueError(f"invalid hybrid study ({label})")


def sources():
    return {name: sha((ROOT / name).read_bytes()) for name in SOURCES}


def cases(stage, round_id):
    require(stage in SEEDS and type(round_id) is int and round_id in (0, 1), "stage")
    seed = SEEDS[stage][round_id]
    long, mixed = paired._workload(seed)
    held = stage == "unseen"
    example = (5 if held else 1) + 2 * round_id

    def numbers(tag, count):
        rng = random.Random(f"hybrid:{tag}:{seed}")
        digits = " ".join(str(rng.randrange(10, 100)) for _ in range(count))
        prompt = "Repeat this list verbatim, using spaces and no other text.\n" + digits
        return paired.Task(tag, prompt, digits, 128)

    def lookup(offset, width):
        # Same factual grading as the paired task, with new record values.
        task = dream_ready.task("repeat", example + offset, width, 5)
        value = str(10000 + (seed * 739 + offset * 31 + width) % 80000)
        return paired.Task(f"lookup-{width}-{offset}", task.prompt.replace(task.expected, value), value, 12)

    tasks = {
        **{f"copy_{width}": long[i] for width, i in COPY.items()},
        "mixed": mixed[0],
        "55_26": [lookup(0, 55), lookup(1, 26)],
        "55_55": [lookup(1, 55), lookup(2, 55)],
        "single": [numbers("only", 13 if held else 9)],
        "uneven": [numbers("left", 23 if held else 11), numbers("right", 17 if held else 7)],
        "late": paired._workload(seed + 500)[1][0],
    }
    names = TIMED if held else TRAIN
    return [(name, tasks[name], (7, 10)[round_id] if name == "late" else 0) for name in names]


def design(stage, depth=2, match=4):
    require(stage in SEEDS and type(depth) is int and 1 <= depth <= 4
            and type(match) is int and 3 <= match <= 12, "plan")
    return {
        "version": VERSION,
        "stage": stage,
        "depth": depth,
        "match": match,
        "slots": 16 if stage == "unseen" else 2,
        "seq_ctx": 1024 if stage == "unseen" else 512,
        "max_rows": 64,
        "threads": 2,
        "seeds": list(SEEDS[stage]),
        "orders": [list(o) for o in ORDERS],
        "loads": [[r[0] for r in cases(stage, i)] for i in range(2)],
        "workload": [sha(encode([[name, lead, [[t.key, t.prompt, t.expected, t.limit] for t in wave]]
                                 for name, wave, lead in cases(stage, i)])) for i in range(2)],
        "model": trace.probe.MODEL,
        **DENY,
    }
