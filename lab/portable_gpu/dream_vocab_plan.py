"""Choose a fresh isolated experiment given auditable pressure and failures."""

from dataclasses import asdict
from json import loads
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_head107_check as historical
from . import dream_vocab_cpu as build
from .dream_match import need

ir = build.ir
PREVIOUS = {
    "prior107plan.json": "c2b31ca502642c456997d37eab6405e2c00be3a9bac1a6ec2f4d9626d40b6220",
    "prior107timed.json": "ddb30b662647220b2f0f7744a7b1f2047db78244f388c5854942aeb4366b028a",
    "prior107lesson.json": "b7e2fb13c4889a0b70fc8c3a32d97a51e24230022037c20056c24b8ae24b7bea",
    "prior107comparison.json": "47f42d8d81e96655b129ec87e7dbb1dd36847eef5c45308bdabca16d917bef5b",
    "attest367.json": "11cc487dc237640673b7c5e12bb7b42297d426d70ec89a358c742759cad66b04",
    "source360.json": "3455e182068a9998181969298f607c18e2d9b62cbc483370e2982a8408770e2c",
}
ISA = ir.old.ISA | {"avx512dq"}


def select(raw, profile):
    for k, v in PREVIOUS.items():
        need(
            k in raw and type(raw[k]) is bytes and sha(raw[k]) == v,
            "changed planning evidence",
        )
    old = loads(raw["prior107plan.json"])
    lesson = loads(raw["prior107lesson.json"])
    prior = loads(raw["prior107timed.json"])
    control = historical.assess(prior)
    failed = loads(raw["attest367.json"])
    need(
        encode(control) + b"\n" == raw["prior107comparison.json"]
        and sha(ir.old.emit(old)) == lesson["candidate"]
        and control["repeated"] == {"narrow": 6, "wide": 0}
        and lesson["tested_only"] == list(range(2, 8))
        and not control["serving_authorized"]
        and not lesson["confirmed_transfer"],
        "changed reference",
    )
    common = {
        "adopt": False,
        "launch_authorized": False,
        "g2": False,
        "usd": 0,
        "gpu_transfer": None,
        "performance_claim": False,
    }
    host = loads(raw["source360.json"])["topology"]
    if encode(host) != encode(profile) or not ISA <= set(profile["features"]):
        return common | {"action": "pause", "reason": "hardware_change"}
    observations = failed["observations"]["363"]["choices"]
    if not (
        observations["failed"] > 0
        and observations["blocked_at_fixed_cost"] == observations["failed"]
        and not any(failed["separate_engine_screen"])
        and not failed["training_from_holdout"]
    ):
        return common | {"action": "pause", "reason": "no_fixed_work_veto"}
    samples = old["profiles"]
    shares = {
        "paired_prompt": [x["pair_share"] for x in samples],
        "narrow_2_7": [x["narrow_share"] for x in samples],
        "wide_8_16": [x["wide_share"] for x in samples],
        "single": [dict(x["width_ns"]).get(1, 0) / x["wave_ns"] for x in samples],
        "complete_head": [
            sum(t for _, t in x["width_ns"]) / x["wave_ns"] for x in samples
        ],
    }
    need(
        len(samples) == 3 and all(0 < t < 1 for row in shares.values() for t in row),
        "incomplete pressure",
    )
    main = max(("wide_8_16", "narrow_2_7", "single"), key=lambda k: min(shares[k]))
    if main != "wide_8_16":
        return common | {"action": "pause", "reason": "changed_workload"}
    programs = ir.universe()
    need(sha(ir.build(programs)) == build.CPP, "unknown programs")
    return common | {
        "action": "isolated_q6",
        "priority": main,
        "baseline": PREVIOUS,
        "arms": [asdict(p) for p in programs],
        "previous_narrow": lesson["tested_only"],
        "signature": [
            [ir.signature(p, wide) for p in programs] for wide in (False, True)
        ],
        "limits": ir.bounds(),
        "pressure": {
            k: {
                "observed": v,
                "maximum_at_fixed_other_cost": median(v),
                "if_half": median(v) / 2,
            }
            for k, v in shares.items()
        },
        "fast_path": "shared_across_columns",
        "operator_only": True,
        "cause": "unknown",
        "device": sha(encode(profile)),
        "scenario": "same_remaining_time",
    }
