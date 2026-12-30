"""A bounded crossover on fresh prompts with balanced ordered neighbours."""

import itertools
import os
import resource
import sys
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_dense_worker as old
from .dream_match import need

CASES = old.CASES
CHUNKS = old.CHUNKS
SYNTHETIC = old.SYNTHETIC
ARMS = old.ARMS
base = old.base


def schedule(stage, case, node, arms):
    need(
        type(case) is int
        and case in range(6)
        and type(node) is int
        and node in range(4)
        and type(arms) is int
        and arms == 8,
        "unknown crossover cell",
    )
    if stage != "timed":
        need(stage in ("exact", "checked"), "unsupported intervention")
        return list(range(arms + 1))
    # Three complete Williams squares. Spread each square over two inputs
    # and permute the layer offsets across successive squares.
    start = ((case % 2) * 4 + node + 3 * (case // 2)) % arms
    row = []
    for pos in range(arms):
        distance = (pos + 1) // 2 if pos % 2 else -(pos // 2)
        arm = 1 + (start + distance) % arms
        row.extend((0, arm, 0, arm, 0, 0))
    return row


def guard():
    for square in range(3):
        slots = set()
        edges = set()
        for case in range(2 * square, 2 * square + 2):
            for node in range(4):
                body = schedule("timed", case, node, ARMS)
                row = body[1::6]
                need(
                    sorted(row) == list(range(1, 9))
                    and body == [v for k in row for v in (0, k, 0, k, 0, 0)],
                    "incomplete crossover",
                )
                slots.update(enumerate(row))
                edges.update(itertools.pairwise(row))
        need(len(slots) == 64 and len(edges) == 56, "unbalanced crossover")


def run(binary, stage, index):
    guard()
    need(
        stage in ("stock", "checked", "parent", "exact", "timed") and index in (0, 1),
        "unknown wave",
    )
    model, identity = base.setup(binary)
    lib = None if stage == "stock" else old.library(stage)
    tracing = stage not in ("stock", "parent")
    stress = []
    if tracing:
        old.guard(lib, ARMS)
        if stage in ("checked", "exact") and index == 0:
            stress = old.synthetic(lib, ARMS)
    panels = []
    with (
        base.closing(base.trace.GgufTokenizer(str(model))) as tok,
        base.engine(model) as e,
    ):
        need(
            e.n_vocab == 248320
            and not e._moe_ordered
            and e.settings["flash_attn"]
            and e.recurrent
            and not e.prefix_reuse
            and e._argmax_only is None,
            "backend",
        )
        e.prefill_batch = True
        for case in CHUNKS[index]:
            sizes = CASES[case]
            seed = 34201 + 2 * case
            ids = old.serving.previous.prompts(tok, seed, sizes)
            samples = []
            if tracing:
                wave, records = old.capture(e, lib, ids, -1)
                n = sum(sizes)
                for node in range(4):
                    witness = old.snapshot(lib, node, n)
                    values = [
                        old.probe(lib, node, m, n, 0)
                        for m in schedule(stage, case, node, ARMS)
                    ]
                    need(
                        old.snapshot(lib, node, n) == witness, "changed GGML reference"
                    )
                    samples.append({"witness": witness, "records": values})
            else:
                wave = old.serving.exercise(e, ids, lib, False)
                records = []
            panels.append(
                {
                    "case": case,
                    "seed": seed,
                    "sizes": list(sizes),
                    "inputs": base.prior.panel.receipt(ids),
                    "live": wave,
                    "operations": records,
                    "probes": samples,
                }
            )
    with patch.object(base.trace, "LIBS", identity["native"]):
        base.trace.loaded(base.trace.gg.bindings())
    need(os.sched_getaffinity(0) == {0, 1}, "changed affinity")
    return {
        "identity": identity,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "stage": stage,
        "index": index,
        "panels": panels,
        "synthetic": stress,
    }


if __name__ == "__main__":
    print(encode(run(sys.argv[1], sys.argv[2], int(sys.argv[3]))).decode())
