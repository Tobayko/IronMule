"""One isolated variation of the delayed V103 probe."""

import os
from pathlib import Path

from ironmule import order_control
from ironmule._experience_store import encode, sha

from . import dream_route_trace as trace
from . import strategy_probe
from .dream_match import need

LENGTHS = (31, 55, 26, 30, 55, 31, 27, 30, 31, 55, 26, 35, 30, 55, 31, 55)
SLOTS = tuple(
    sorted(range(10), key=LENGTHS.__getitem__)
    + sorted(range(10, 16), key=LENGTHS.__getitem__)
)
ARMS = "".join(order_control.design()["panels"])
SUBSETS = {
    "early": list(range(10)),
    "late": list(range(10, 16)),
    "late26": [10],
    "late55": [13, 15],
    "singles": [10, 11, 12, 14],
    "all": list(range(16)),
}


def inputs(tok):
    ids = strategy_probe._prompts(tok, 16, True, 3, modern=True)
    jobs = [ids[i] for i in strategy_probe._INTERLEAVE]
    need(
        tuple(map(len, jobs)) == LENGTHS and len(set(map(tuple, jobs))) == 16,
        "wrong workload",
    )
    return jobs


def receipt(jobs):
    return [{"length": len(v), "prompt": sha(encode(v))} for v in jobs]


def identity():
    fields = Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines()
    model = [
        f
        for f in fields
        if f.split(":")[0].strip() in {"model name", "flags", "microcode"}
    ]
    need(len(model) >= 2, "unknown local processor")
    return {
        "cpu": sha(encode(model)),
        "affinity": sorted(os.sched_getaffinity(0)),
        "model": trace.data.EXCERPT,
        "native": trace.LIBS,
        "binding": trace.BINDING,
        "threads": 2,
        "backend": "ggml_cpu",
        "blocks": 4,
        "gpu": False,
        "flash": True,
        "sequences": 16,
    }
