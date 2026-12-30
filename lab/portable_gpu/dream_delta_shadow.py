"""One fixed ablation after CPU occupancy diagnosis. Never install an alternate backend."""

import argparse
import ctypes as C
import fcntl
import os
import signal
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_delta as plan
from . import dream_delta_tiles as tiles
from . import dream_prompt_worker as base

p, need, checkpoint = plan.p, plan.need, base.checkpoint
PARENT = "1365663ff5ad11fc07ac93f864a0b2552a540d3483427f292b681d25d27f9ac8"
BINARY = "0ef63a0c079f28bf64b4da09c4e5a2d6bbed669ce676dff2fc7776e371918c08"
SOURCE = "a29b289b6e8369ff088cbab4dca15cf6589b860bef7a4f87e49329110e10f231"


def tasks():
    fresh = []
    for i, t in enumerate(plan.tasks()):
        value = str(85173 + 139 * i)
        fresh.append(
            plan.old.trace.prompts.Task(
                f"{270 + i}." + t.key.split(".", 1)[1],
                t.prompt.replace(t.expected, value),
                value,
                t.limit,
            )
        )
    retired = (
        plan.tasks()
        + plan.old.tasks()
        + plan.old.prior.enrollment()
        + p.panel("repeat", range(1, 10))
    )
    need(
        len({t.prompt for t in fresh} - {t.prompt for t in retired})
        == len({t.expected for t in fresh})
        == 30,
        "task leakage",
    )
    return fresh


def panel(index, width, direction):
    need(
        index in range(3) and direction in (0, 1) and width in plan.old.WIDTHS,
        "unknown panel",
    )
    block = tasks()[10 * index : 10 * index + 10]
    return (
        block[:6]
        + (block[6:8] if width == 26 else block[8:])[:: -1 if direction else 1]
    )


def design(db):
    parent = plan.record(db, "decision")
    need(
        parent
        and sha(encode(parent["payload"])) == PARENT
        and parent["payload"]["next"] == "ablate_row_locality",
        "unverified diagnosis",
    )
    return [parent["id"]], {
        "parent": PARENT,
        "enrollment": p.identity(tasks()),
        "tiles": list(tiles.TILES),
        "schedule": [
            [i, w, d, a, p.identity(panel(i, w, d))]
            for i, w, d, a in plan.old.schedule("profile")
        ],
        "attempts": 1,
        "deadline_ns": 60_000_000_000,
        "build": {
            "binary": BINARY,
            "source": SOURCE,
            "unit": tiles.probe.UNIT,
            "objects": tiles.probe.build.OBJ_HASH,
        },
        "trial": plan.scope("shadow", "tiles", "trace", "build", "search"),
        "controls": plan.old.scope("worker", "proof", "review"),
        "forecast": "at_least_one_tile_beats_stock_in_every_matched_cell",
        "shadow_only": True,
        **plan.DENY,
    }


class Trace(plan.trace.Trace):
    def __init__(self, joined, keys, start, direction):
        self.joined, self.keys, self.start = joined, keys, start
        self.calls, self.profile = [], []
        path = Path(os.environ["LLAMA_CPP_LIB_PATH"]) / "libggml-cpu.so.1"
        need(sha(path.read_bytes()) == BINARY, "wrong binary")
        self.native = C.CDLL(str(path))
        self.native.im_tiles_begin.argtypes = [C.c_int]
        self.native.im_tiles_begin.restype = None
        self.native.im_tiles_end.argtypes = [C.POINTER(C.c_int64)]
        self.native.im_tiles_end.restype = C.c_int
        self.lib = SimpleNamespace(
            im_delta_begin=lambda: self.native.im_tiles_begin(direction)
        )

    def stop(self):
        buffer = (C.c_int64 * (2 * 18 * 16))()
        need(self.native.im_tiles_end(buffer) == 18, "layer count")
        layers = [[] for _ in range(18)]
        for t in (0, 1):
            for i, layer in enumerate(layers):
                offset = 16 * (t * 18 + i)
                layer.append(buffer[offset : offset + 16])
        self.profile.append(layers)


def costs(nodes, width, streams, direction):
    need(
        type(nodes) is list
        and len(nodes) == 18
        and width in (26, 55)
        and streams in (1, 2)
        and direction in (0, 1),
        "shape",
    )
    totals = [0] * 7
    compared = 0
    for i, layer in enumerate(nodes):
        need(type(layer) is list and len(layer) == 2, "workers")
        seen = 0
        for t, r in enumerate(layer):
            need(
                type(r) is list
                and len(r) == 16
                and all(type(v) is int for v in r)
                and r[:5] == [t, i, width, streams, direction],
                "record",
            )
            mask, n, hits, size = r[5:9]
            need(
                0 < mask < 256
                and mask & (1 << t)
                and not seen & mask
                and mask.bit_count() == n
                and hits == 7 * n
                and size == hits * 2 * streams * 128 * (128 + width) * 4
                and min(r[9:]) > 0,
                "shadow coverage",
            )
            seen |= mask
            compared += size
            for k, ns in enumerate(r[9:]):
                totals[k] += ns
        need(seen == 255, "missing chunk")
    return totals, compared


def waves(e, tok, design, folder):
    from functools import partial

    rows = base.trial.reference(e, tok, tasks())
    checkpoint(folder, "reference.json", rows)
    need(
        len(rows) == 30 and all(row[-1] == "correct" for row in rows),
        "serial reference",
    )
    refs = {row[0]: row[2] for row in rows}
    e.prefill_batch = True
    data = []
    for i, w, d, arms, receipt in design["schedule"]:
        jobs = panel(i, w, d)
        need(p.identity(jobs) == receipt, "enrollment")
        ids = {t.key: p.render(tok, t) for t in jobs}
        for a in arms:
            with patch.object(base.profile, "Trace", partial(Trace, direction=d)):
                row = base.measure(e, ids, jobs, a)
            row.update(index=i, width=w, direction=d)
            data.append(row)
            checkpoint(folder, f"wave-{len(data):02}.json", row)
            need(
                row["elapsed"] <= design["deadline_ns"]
                and all(
                    j["tokens"] == refs[k] and j["reason"] == "eos"
                    for k, j in row["jobs"].items()
                ),
                "quality or deadline",
            )
            need(len(row["profile"]) == (1 if a == "P" else 2), "profile count")
            for nodes in row["profile"]:
                costs(nodes, w, 2 if a == "P" else 1, d)
    return {"reference": rows, "waves": data}


def execute(gguf, design, folder):
    header = p.trace.cpu(gguf, BINARY)
    from ironmule.ggml_engine import GgmlEngine
    from ironmule.gguf_tokenizer import GgufTokenizer

    with (
        closing(GgufTokenizer(str(gguf))) as tok,
        closing(
            GgmlEngine(
                str(gguf),
                seqs=16,
                seq_ctx=1024,
                threads=2,
                speculate=False,
                kv_unified=False,
                flash_attn=True,
            )
        ) as e,
    ):
        need(
            not e.prefill_batch
            and not e.policy
            and not e._moe_ordered
            and os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
            and not any(k.startswith("IRONMULE_MOE_") for k in os.environ),
            "fixture",
        )
        result = waves(e, tok, design, folder)
    need(p.trace.cpu(gguf, BINARY) == header, "changed machine")
    return {**header, "plan": sha(encode(design)), **result}


def collect(gguf, store):
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        parents, fixed = design(db)
        need(not plan.record(db, "shadow_claim"), "consumed claim")
        plan.save(db, "shadow_claim", fixed["trial"], fixed, parents)
        folder = store / "shadow"
        folder.mkdir(mode=0o700)
        raw = execute(gguf, fixed, folder)
        need(design(db)[1] == fixed, "changed code")
        checkpoint(folder, "complete.json", {"raw": sha(encode(raw))})
        return raw
    finally:
        os.close(fd)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--store", type=Path, required=True)
    args = cli.parse_args()
    signal.alarm(480)
    print(encode(collect(args.model, args.store)).decode())
