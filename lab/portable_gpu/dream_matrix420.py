"""Reconcile predictions against every SM86 entry. Never infer elapsed time.

A register constraint is not a benefit if it moves data to local memory.
Unverified rows stay visible but have null unproved fields.
"""

from collections import Counter

from ironmule._experience_store import sha

from . import dream_header296 as record
from . import dream_matrix416_profile as review
from . import dream_matrix419 as projection
from .dream_match import need

planner = projection.planner
device = projection.device
get = record.get
experiment = planner.experiment


def launch(ptx, blocks):
    need(
        type(blocks) is int
        and blocks in (1, 3)
        and ptx.count(b".maxntid") == ptx.count(b".minnctapersm") == 1
        and (b"\n.maxntid 256, 1, 1\n.minnctapersm " + str(blocks).encode() + b"\n")
        in ptx
        and b".maxnreg" not in ptx
        and b".reqntid" not in ptx,
        "launch constraint did not reach PTX",
    )


def screen(assembly, ptx, image, config, parent):
    arm = config["arm"]
    launch(ptx, config["bounds"] or 1)
    symbol = device.symbol(arm)
    need(
        image["section"] == symbol
        and image["unchanged"] == 128
        and image["entry"] == sha(ptx)
        and ptx.startswith(b".entry " + symbol[6:].encode() + b"(")
        and type(image["registers"]) is int
        and 0 < image["registers"] <= 255,
        "foreign image",
    )
    code = review.m.parse(assembly, image)
    start, barrier, last = review.reducer.a.boundaries(code)
    ops = Counter(op.split(".")[0] for _, op, _ in code)
    before = Counter(op for pred, op, _ in code[start:barrier] if pred != "@!PT")
    loop = Counter(op for pred, op, _ in code[start : last + 1] if pred != "@!PT")
    sites = last + 1 - start
    physical = {
        "code": image["code"],
        "registers": image["registers"],
        "loop_sites": sites,
        "pre_barrier_sites": barrier - start,
        "instructions": len(code),
        "local_stores": ops["STL"],
        "local_loads": ops["LDL"],
        "forks": loop["BRA"] - 1,
        "inner_s2r": before["S2R"],
        "extra_bank_rounds": None,
        "producer_audited": False,
        "coordinates_verified": False,
        "global_addresses_assumed": True,
        "dynamic_execution": False,
        "shared_bytes": config["shared_bytes"],
        "qualified": False,
    }
    reasons = []
    if ops["STL"] or ops["LDL"] or b".local" in ptx:
        reasons.append("local_memory")
    if loop["BRA"] != 1:
        reasons.append("control_flow")
    if not reasons:
        verified = review.condition(
            assembly, ptx, image, config, symbol, parent["coefficient_bits"]
        )
        need(
            verified["loop_sites"] == sites
            and verified["sum_order"] == parent["sum_order"]
            and verified["shared_waves"] == parent["shared_waves"]
            and verified["straight_loop"],
            "different reduction or traffic",
        )
        physical.update(verified, producer_audited=True, coordinates_verified=True)
    physical["rejection"] = reasons
    return physical


def prediction(config, row, parent):
    rule = config["prediction"]
    comparisons = {}
    errors = {}
    for metric, key in (
        ("loop_sites", "max_sites"),
        ("registers", "max_registers"),
        ("extra_bank_rounds", "extra_bank_rounds"),
    ):
        if rule[key] is None:
            continue
        miss = None if row[metric] is None else row[metric] - rule[key]
        errors[metric] = miss
        comparisons[metric] = (
            None
            if miss is None
            else (miss <= 0 if key.startswith("max_") else miss == 0)
        )
    return {
        "delta_from_parent": {
            m: None if row.get(m) is None else row[m] - parent[m]
            for m in planner.METRICS
        },
        "deviation": errors,
        "meets_prediction": comparisons,
        "static_only_consistent": not row["rejection"]
        and all(v is True for v in comparisons.values()),
        "ttft_change_ns": None,
    }


def result(raw, table, design):
    rows = {}
    scores = {}
    for arm in planner.ARMS:
        receipt = get(raw, "asm-" + arm)
        cfg = design["cases"][arm]
        parent = table[cfg["parent"]]
        assembly = review.plain(raw["sass-" + arm + ".z"])
        need(
            receipt["blocked"] is True and receipt["step"]["stdout"] == sha(assembly),
            "disassembly binding",
        )
        row = screen(
            assembly, review.plain(raw[f"entry-{arm}.z"]), receipt["image"], cfg, parent
        )
        rows[arm] = row
        scores[arm] = prediction(cfg, row, parent)
    crosses = {}
    for p in planner.PARENTS:
        need(rows[p + "m"]["code"] != table[p]["code"], "map absent")
        measures = {
            k: {
                m: row[m]
                for m in (
                    "loop_sites",
                    "registers",
                    "instructions",
                    "forks",
                    "shared_bytes",
                )
            }
            for k, row in [
                ("control", table[p]),
                *((a, rows[p + a]) for a in planner.ACTIONS),
            ]
        }
        crosses[p] = experiment.factorial(measures, "mb", "control")
    return {
        "images": rows,
        "predictions": scores,
        "crosses": crosses,
        "consistent": [k for k in planner.ARMS if scores[k]["static_only_consistent"]],
        "known_spills": [
            k for k in planner.ARMS if "local_memory" in rows[k]["rejection"]
        ],
        "predicted_latency_ns": None,
        "measured_speedup": None,
        "hardware_maximum": False,
        "device_execution": False,
        "qualified": False,
        "g2": False,
        "adopt": False,
    }
