"""One real CPU excerpt intervention on fresh prompt sets, fixed release order."""

import resource
import sys

from ironmule._experience_store import encode, sha

from . import dream_inner105_trial as previous
from . import dream_pack106 as plan
from .dream_match import need

base = previous.base


def inputs(tok, test):
    seed, width, initial = test
    if initial:
        jobs = base.inputs(tok, seed)
        s = base.prior.panel.strategy_probe
        for index, size in plan.EXTRA.get(initial, {}).items():
            jobs[index] = s._specimen(tok, seed, s._INTERLEAVE[index])[:size]
    else:
        jobs = previous.family.pair(tok, seed, width)
    need(
        len(set(map(tuple, jobs))) == len(jobs) and len(jobs[-1]) == width,
        "changed panel",
    )
    return jobs


def census(tok):
    table = [base.prior.panel.receipt(inputs(tok, test)) for test in plan.CASES]
    need(len({x["prompt"] for row in table for x in row}) == 50, "duplicate selection")
    return table


def run(binary, stage):
    model, identity = base.setup(binary)
    if stage == "stock":
        need(binary == base.build.LIBS["ggml-cpu"], "wrong control")
    lib = None if stage == "stock" else previous.controller()
    schedule = {
        "stock": ["stock"],
        "checked": ["verify"],
        "exact": ["A", "B"],
        "timed": [a for order in previous.ORDERS for a in order],
    }[stage]
    records = []
    with (
        base.closing(base.trace.GgufTokenizer(str(model))) as tok,
        base.engine(model) as e,
    ):
        e.prefill_batch = True
        need(
            e.n_vocab == 248320 and not e._moe_ordered and e.settings["flash_attn"],
            "backend mismatch",
        )
        table = census(tok)
        for test, row in zip(plan.CASES, table, strict=True):
            ids = inputs(tok, test)
            for arm in schedule:
                record = previous.wave(e, ids, test, arm, lib, stage != "timed")
                need(record["inputs"] == sha(encode(row)), "changed workload")
                records.append(record)
    with previous.patch.object(base.trace, "LIBS", identity["native"]):
        base.trace.loaded(base.trace.gg.bindings())
    return {
        "identity": identity,
        "stage": stage,
        "records": records,
        "inputs": table,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    print(encode(run(sys.argv[1], sys.argv[2])).decode())
