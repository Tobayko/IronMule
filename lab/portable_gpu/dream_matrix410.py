"""Choose legal producer/consumer placements from the audited V293 loop.

The seven interventions form a closed factorial. It has no route to a
service override, a model update, or a request for paid hardware.
"""

import json
import zlib
from collections import Counter
from itertools import combinations

from ironmule import matrix_layout as layout
from ironmule._experience_store import encode, sha

from . import dream_bank280 as machine
from . import dream_header293 as base
from . import dream_header297_memory as history
from .dream_match import need

PROTOCOL = "a94a073d5f4a58c72ac486e1a3ebe3102225493518aa77b6a412cb4038346477"
PRIMARY = "lxy"
ARMS = tuple("".join(c) for size in (1, 2, 3) for c in combinations("lxy", size))
CONTROL = "wide"
KEYS = (
    "pre292.md",
    "mmq-load-tiles.cuh",
    "entry-packed.z",
    "sass-packed.z",
    "images280.json",
    "attest281.json",
    "inventory230.json",
    "lesson291.json",
    "attest271.json",
    "policy292.json",
    "images294.json",
    "entry-wide.z",
    "sass-wide.z",
    "attest296.json",
    "stock293.z",
)
PINS = {k: (history.INPUTS | history.PINS)[k] for k in KEYS} | {
    "protocol410.md": PROTOCOL
}


def treatment(arm):
    need(type(arm) is str and arm in ARMS + (CONTROL,), "unknown matrix schedule")
    lx = arm != CONTROL and "l" in arm
    x = "x" in arm
    y = "y" in arm
    row_stride = layout.pitch(32, 16 if x else 8, limit=56)
    need(row_stride is not None, "no matrix pitch")
    y_words = 16 * 36 + int(y) * 16 * 8
    shared = 4 * (8 + y_words + 128 * row_stride)
    need(shared % 16 == 0 and 0 < shared <= 41280, "unsupported shared budget")
    return {
        "arm": arm,
        "row": row_stride,
        "y_words": y_words,
        "rhs": lx,
        "x": x,
        "y": y,
        "shared_bytes": shared,
        "rhs_scalar": 0 if lx else 16,
        "rhs_matrix": 4 if lx else 0,
        "producer_half": 8 * (int(x) + int(y)),
        "consumer_half": 32 * (2 - int(x) - int(y)),
    }


def plan(raw):
    for k, digest in PINS.items():
        need(type(raw[k]) is bytes and sha(raw[k]) == digest, "changed planning input")
    previous = base.planner.plan(raw)
    need(
        encode(previous) + b"\n" == raw["policy292.json"]
        and previous["primary"] == CONTROL,
        "different control",
    )
    image = json.loads(raw["images294.json"])["images"][CONTROL]
    loop = machine.body(machine.parse(zlib.decompress(raw["sass-wide.z"]), image))
    known = json.loads(raw["attest296.json"])["static"][CONTROL]
    need(
        machine.track(loop) == known["dot_order"] == list(range(8))
        and known["physical"] == image["code"]
        and image["registers"] == known["registers"] == 90
        and not known["executed"]
        and len(loop) == known["loop_sites"] == 358,
        "unrecognized physical control",
    )
    operations = Counter(op for pred, op, _ in loop if pred != "@!PT")
    need(
        operations["LDS"] == 16
        and operations[machine.HALF] == 64
        and operations[machine.LD] == 4
        and operations[machine.MMA] == 8
        and operations[machine.FUSED] == 64,
        "no target",
    )
    work = json.loads(raw["inventory230.json"])["time"]["55+55"]
    ceiling = previous["all_q4_ceiling"]
    need(
        work["markers"] == 12
        and work["ns"]["q4_matrix"] == ceiling["delete_ns"]
        and work["span_ns"] == ceiling["span_ns"] == sum(work["ns"].values()),
        "timing evidence",
    )
    return {
        "schema": "ironmule.matrix-placements/1",
        "protocol": PROTOCOL,
        "source": image["code"],
        "control": CONTROL,
        "markers": work["markers"],
        "observed_ns": work["ns"],
        "whole_q4_upper_bound": ceiling,
        "measured_active_j8_ns": None,
        "measured_ttft_effect_ns": None,
        "loop_sites": len(loop),
        "registers": image["registers"],
        "matrix": layout.cooperative_rhs(),
        "cases": {arm: treatment(arm) for arm in (CONTROL, *ARMS)},
        "order": list(ARMS),
        "prediction_minimum_sites": PRIMARY,
        "evidence": "static_only",
        "next": "isolated_offline_checks",
        "device_execution": False,
        "grant": False,
        "adopt": False,
        "g2": False,
    }
