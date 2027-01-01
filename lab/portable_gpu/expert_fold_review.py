"""Audit the archived CPU checks, compiler receipts and expert work models.

Replays use public histograms. They neither run an object file nor infer
device correctness, board timings or a performance qualification.
"""

from __future__ import annotations

import json

from ironmule._experience_store import encode, sha

from . import expert_fold_advice as advice
from . import expert_fold_check as checks
from . import expert_fold_counts as costs
from . import expert_fold_cross as cross
from . import expert_fold_host as host
from . import expert_fold_parity as parity
from .dream_match import need

build = checks.base
read = checks.prior.read
DATA = build.ROOT / "q4k-expert-fold-20270101.json"
PIN = "1bdf2f554418892e4d9e5aaee67185b25770f30e1482c1508f566cae87370d2c"
CONSUMER = "309f9f3fdb7c65c833487a5f4c804e4a60f4995b10945f111b4fd8e8f4136af7"


def check_consumer(report, images):
    """Tie both PTX variants and their deliberate faults to the original build."""
    grid = images["grid"]["record"]
    need(all(block["record"][flag] is False for block in images.values() for flag in ("linked", "invoked"))
         and report["gpu_execution"] is False, "unverified execution")
    need(set(report["ptx"]) == {"fold", "wide"} and set(report["negative"]) == set(host.FAULTS)
         and all(f["asserted"] is True for f in report["negative"].values()), "missing controls")
    need(len({report["program"], *(v["program"] for v in report["negative"].values())}) == 4,
         "aliased negative controls")
    for mode, variant in report["ptx"].items():
        flags = list(grid["arms"][mode]["flags"])
        flags[flags.index("-c")] = "--ptx"
        flags[-1] = mode + ".ptx"
        need(variant["source"] == grid["arms"][mode]["source"] and variant["flags"] == flags
             and variant["ops"]["ld.local"] == variant["ops"]["st.local"] == 0, "unmatched PTX")
    need(sha(encode(report)) == CONSUMER, "consumer drift")


def records():
    doc = read(DATA, PIN)
    checks.check_union(doc["images"])
    check_consumer(doc["consumer"], doc["images"])
    need(all(doc[key][flag] is False for key in doc if key != "images" for flag in build.maps.study.DENY),
         "unexpected authority")
    return doc


def audit():
    doc = records()
    maps = read(build.FOLD_MAPS, build.FOLD_PIN)
    prior = advice.forecast()
    for key, value in (("costs", costs.inputs()), ("prior", prior),
                       ("score", advice.compare(prior, maps["transfer"])),
                       ("cross", cross.report()), ("parity", parity.report())):
        need(encode(doc[key]) == encode(value), "replay drift in " + key)
    return doc


def brief(doc):
    primary = doc["costs"]["groups"]
    sensitivity = [doc["parity"][key]["summary"] for key in ("captured", "stress", "extra")]
    return {
        "scope": "Source-level work, hypothetical cache schedules and offline checks only",
        "receipt": PIN,
        "nonempty_tiles": {
            group: [primary[group]["work"][key + "_tiles"] for key in ("original", "candidate")]
            for group in ("serial_149", "old_pairs", "serial_55", "serial_26", "transfer661")
        },
        "dispatch": doc["consumer"]["check"],
        "placement": doc["images"]["parity"]["record"]["arms"][parity.ARM]["check"],
        "parity_cache_regressions": {k: sum(x[k]["worse"] for x in sensitivity) for k in sensitivity[0]},
        "prediction_errors": doc["score"]["error"],
        "strict_selection_gain": doc["score"]["strict_selection_gain"],
        "device_time": None, **build.maps.study.DENY,
    }


if __name__ == "__main__":
    print(json.dumps(brief(audit()), indent=2, allow_nan=False, sort_keys=True))
