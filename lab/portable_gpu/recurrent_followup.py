"""Predeclared transfer and ablation panel for multi-pair prefix sharing.

Run after reviewing the first blind split. These seeds are independent of
the earlier calibration, the first study and the 35B service. A and AA use
ordinary paired prefill. B uses the cursor and shares one common prefix.
C keeps the cursor alone. D repeats the same prefix at the same boundaries.
The ablations follow the three main arms and cannot replace either control.
"""

from __future__ import annotations

import random
from dataclasses import asdict

from ironmule._experience_store import encode, sha
from ironmule.ggml_recurrent import RecurrentPlan

from . import recurrent_panel as p
from .recurrent_fanout import Fanout, FanoutEngine

SEEDS = (2093071, 2093117)
ORDERS = (("A", "B", "AA", "C", "D"), ("B", "A", "AA", "D", "C"))
# Row penalties are hypotheses under test. They are not measured transfer times.
SHARE, REPEAT = Fanout("share", 12, 3), Fanout("repeat", 12, 3)
RULES = {"B": SHARE, "C": None, "D": REPEAT}
ABLATE = ("copy_2", "copy_4", "four", "mixed", "unknown")
EXTRA = (
    "lab/portable_gpu/recurrent_fanout.py",
    "lab/portable_gpu/recurrent_followup.py",
    "ironmule/ggml_binary.py",
    "ironmule/_experience_store.py",
)


def sources():
    return {**p.sources(), **{file: sha((p.ROOT / file).read_bytes()) for file in EXTRA}}


def cases(i, label):
    p.require(type(i) is int and i in (0, 1) and label in RULES.keys() | {"A", "AA"}, "transfer case")
    seed = SEEDS[i]
    long, mixed = p.paired._workload(seed)

    def records(count, offset=0):
        rng = random.Random(f"hybrid:records:{seed}:{offset}")
        waves = []
        for j in range(count):
            width = 55 if j % 4 < 2 else 26
            base = p.dream_ready.task("repeat", (j + offset) % 9 + 1, width, 5)
            value = str(rng.randrange(10000, 20000))
            waves.append(p.paired.Task(f"numeric-{j}", base.prompt.replace(base.expected, value), value, 12))
        return waves

    def unfamiliar():
        # New prompt lengths and a known ambiguity in a previously unseen list.
        # All values are determined before any candidate is run.
        rng = random.Random(f"hybrid:unknown:{seed}")
        waves = []
        for j, size in enumerate((19 + i, 19 + i, 19 + i, 19 + i)):
            values = [str(rng.randrange(10, 100)) for _ in range(size)]
            values[13:15] = values[3:5]
            answer = " ".join(values)
            prompt = ("Copy these numbers exactly in the same order. "
                      "Output only the numbers separated by spaces: " + answer)
            waves.append(p.paired.Task(f"ambiguous-{j}", prompt, answer, 95))
        return waves

    # Use distinct input values and keys even for repeated prompt shapes.
    four = [*records(2), *records(2, 5)]
    four = [p.paired.Task(f"lookup-{j}", t.prompt, t.expected, t.limit) for j, t in enumerate(four)]
    staggered = p.paired._workload(seed + 500)[1][0]
    panel = [
        ("copy_2", long[0], 0), ("copy_4", long[2], 0),
        ("four", four, 0), ("unknown", unfamiliar(), 0),
        ("mixed", mixed[0], 0), ("split", staggered, (7, 10)[i]),
        ("late", records(16, 2), 2), ("uneven", records(3, 4)[1:], 0),
        ("copy_8", long[4], 0), ("copy_16", long[6], 0),
    ]
    return [row for row in panel if label not in ("C", "D") or row[0] in ABLATE]


def design():
    return {
        "version": "hybrid-transfer/1", "stage": "transfer", "depth": 2, "match": 6,
        "anchored": True, "slots": 16, "seq_ctx": 1024, "max_rows": 64, "threads": 2,
        "seeds": list(SEEDS), "orders": [list(r) for r in ORDERS],
        "workload": [{arm: sha(encode([[name, lead, [asdict(t) for t in wave]]
                                      for name, wave, lead in cases(i, arm)])) for arm in order}
                     for i, order in enumerate(ORDERS)],
        "fanout": {k: asdict(v) if v else None for k, v in RULES.items()},
        "model": p.trace.probe.MODEL, **p.DENY,
    }


def engine(model, plan, arm):
    p.require(arm in ORDERS[0], "transfer arm")
    verification = (RecurrentPlan(plan["depth"], plan["slots"], plan["match"], anchored=True)
                    if arm in RULES else None)
    return FanoutEngine(
        str(model), threads=plan["threads"], seqs=plan["slots"], seq_ctx=plan["seq_ctx"],
        max_rows=plan["max_rows"], speculate=False, flash_attn=True, fanout=RULES.get(arm),
        _recurrent_plan=verification,
    )
