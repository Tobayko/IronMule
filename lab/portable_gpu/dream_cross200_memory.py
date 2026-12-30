"""Retain the crossed stimulus study without giving simulations a performance label."""

import zlib
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_cohort196_memory as prior
from . import dream_cross198 as native
from . import dream_cross199 as controls
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "3a02c522ca4d7f06f258a7e4783f29f5421cbad128b2dcb3cc97c3de9ededc47"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in (
        "graph195.json",
        "reference.json",
        "device173.json",
        "simulation194.json",
        "faults194.json",
    )
}
PINS = {
    "pre197.md": "bd5bb8ce729538d0eb86cb14c9130586387bd3f00655c899d06d8e5b76de9fb4",
    "pre199.md": "25efbfa579ff300a1d6e2e33f1e3cd5bdae695e82cabc601a496bf128e479707",
    "lesson196.json": "3b57d61175ae717d3c79ca8ad7b3ee9018b0c724f7686aac287f5f5ec792f514",
    "design197.json": "83f8557fea3036e1881ddea3556ec175d162d66111c7f22a65cbfbebc8490a11",
    "range197.json": "62280218aaa4ca9c411c3f42d91190bb1fa00d28f821d9219d49744b6389de7f",
    "before198.json": "3a22f525ebd6b9c3d837638ceeeb601531b8f7458c278b4d8be38ec29e801e11",
    "build198.json": "83f3e30049bb21250fa75d883760d6780b7b5539e8532dfae8fe4002916b6c3f",
    "native198.json": "52ac132a94bfae36ea428580902dcf3ae868bbc493611348e658fc8f219d6bd2",
    "mapped198.z": "c2746303edca4c2e9fb4b0f8b2af7676ea8782762a02e4ccb10c3e4986622596",
    "check198.json": "1a8a85bc62742c1893fb128ced294b631120d9b9fcebd3c89a38d0032d87b250",
    "first198.cpp": "418472d84812ed0b625bd0e537e32286f10aa79f3be1d708a7eb44e5d4b0eabf",
    "begin198.json": "9ded7fcdbb1b1ba2854cf075ab14a9dafd878736d3f2c02d1aff807de3ca8bf7",
    "checked198.json": "99ff8063e92e916283e3a3e8c23f251064cfb8b18a7915bc50745bd4f8dd1325",
    "addresses198.z": "f68374fbc0aff38a5370a0e67ee6a888f828544b14fd42033017b558ae680719",
    "verified198.json": "daec44df82d2b935327f75dd31d7fb1c967d052dced4d02a32d9e28032ddac42",
    "contrast199.json": "4d97f96b843d9db8552b8f0f5a3100b5841f13e5e9aa9298ad4d08fe898bc161",
    "schedule199.json": "1e533236218b5cffcb582098c73b4d79c70bbf4be56cbed65fb151950fbe1b6b",
}
OTHER = {
    "lab/portable_gpu/dream_cross198.cpp": "b4bd00308c05ff021a12355ac00ec2addb914d4aaa9cdfe41597e45ec139ee43",
    "tests/engine/test_dream_cross197.py": "dbe3c1070e35e5227e9338a952b016b6198495cb5b9fdb8c406e9a81165ab614",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def coverage():
    values = []
    for j in (8, 16):
        for n in range(2 * (2 * j - 3), 299):
            _, arms = native.cross.design(n, j)
            values.append([n, j, sha(encode(arms))])
    return {"sizes": len(values), "digest": sha(encode(values))}


def first_output(current, details):
    """The first scalar build emitted the same maps but only write counts."""
    result = bytearray()
    offset = 0
    for row in details:
        size = 4 * (row["full_records"] * 16 + row["n"] * 8 * 8)
        result.extend(current[offset : offset + size])
        offset += size
        for count in row["writes"]:
            result.extend(current[offset : offset + 4])
            offset += 4 + 4 * count
    need(offset == len(current), "unclaimed descriptors")
    return bytes(result)


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    need(
        all(
            sha((Path(__file__).parents[2] / name).read_bytes()) == digest
            for name, digest in OTHER.items()
        ),
        "changed supporting source",
    )

    def parse(name):
        return source.PARSE(raw[name + ".json"])

    parent = parse("lesson196")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["required"]
        == "require_independent_origin_and_discordant_routing_contrasts_before_attribution"
        and not any(parent[k] for k in p.plan.DENY)
        and parent["trial"] == INPUTS["graph195.json"]
        and parent["comparisons"] == parse("graph195")["comparisons"]
        and not parse("faults194")["execution_proof"]
        and all(x["simulation"] for x in parse("simulation194")),
        "stale diagnosis",
    )
    reference = raw["reference.json"]
    designs = parse("design197")
    data, calculated = native.prepare(reference)
    need(
        encode(calculated) == encode(designs) and parse("range197")["sizes"] == 514,
        "different interventions",
    )
    mapped = zlib.decompress(raw["addresses198.z"])
    detail = native.check_maps(mapped, designs)
    need(
        encode(detail) == encode(parse("verified198"))
        and detail["records"] == parse("check198")["records"]
        and first_output(mapped, detail["records"])
        == zlib.decompress(raw["mapped198.z"]),
        "different descriptor writes",
    )
    first = parse("native198")
    last = parse("checked198")
    build = parse("build198")
    checks = [first["transport"], *last["stages"]]
    need(
        build["binary"] == first["binary"]
        and build["args"] == [s["cmd"] for s in last["stages"]]
        and len(checks) == 5
        and all(
            s["children"] == [0] and s["stderr"] == sha(b"") and s["ns"] > 0
            for s in checks
        )
        and first["transport"]["returncode"] == 0
        and all(s["status"] == 0 for s in checks[1:]),
        "unclean worker",
    )
    for start, result, driver, payload in (
        ("before198", first, PINS["first198.cpp"], zlib.decompress(raw["mapped198.z"])),
        ("begin198", last, OTHER["lab/portable_gpu/dream_cross198.cpp"], mapped),
    ):
        target = parse(start)
        need(
            result["source"] == target["source"] == driver
            and result["actual"]
            == result["expected"]
            == target["expected"]
            == sha(payload)
            and result["bytes"] == len(payload)
            and result["data"] == target["input"] == sha(data)
            and result["isolated"]
            and not result["device_execution"]
            and result["sanitizers"] == ["undefined", "bounds"],
            "invalid execution",
        )
    schedule = controls.study(designs)
    need(
        encode(schedule) == encode(parse("schedule199"))
        and encode({k: v for k, v in schedule.items() if k != "null"})
        == encode(parse("contrast199")),
        "unreproducible schedule",
    )
    return parent, detail, schedule


def diagnose(reports):
    parent, detail, schedule = reports
    need(
        detail["checks"] == 768
        and detail["changes"] == detail["negative_checks"] == 576
        and schedule["triples"] == [16, 64]
        and schedule["row_bias_example"]["diagonal"] != 0
        and not schedule["cause_confirmed"],
        "changed coverage",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["schedule199.json"],
        "level": "isolated_cpp20_diagnostic_maps_and_synthetic_crossover",
        "hypothesis": "aggregate_pair_count_alone_determines_logical_weight_block_visits",
        "observation": "tile_occupancy_and_pair_count_can_be_varied_separately_at_fixed_scatter",
        "assumption": "pinned_110_row_launch_geometry_only",
        "logical110": schedule["logical110"],
        "comparison_budget": schedule["scheduled_per_pass"],
        "native_checks": detail["checks"],
        "diagnostic_writes": detail["primary"],
        "isolated_only": True,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [*parent["skip"], "infer_cache_or_time_from_logical_assignment"],
        "unresolved": parent["unresolved"]
        + ["block_drift", "longer_history", "live_route_support"],
        "metric_deltas": None,
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "require_independent_live_provenance_and_route_support_before_time_attribution",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "cross200_memory",
        "cross197",
        "cross198",
        "cross199",
        "cohort196_memory",
        "cohort193",
        "graph195",
        "store186",
        "vectors182",
        "dual182",
        "reuse173",
        "ggml161_build",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "cohort196_lesson")
        proof = p.plan.record(db, "cohort196_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and all(db.read_artifact(proof["id"], k) == raw[k] for k in INPUTS),
            "missing previous study",
        )
        tip = parent
        for key in ("cross200_evidence", "cross200_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "cross200_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "cross200_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["schedule199.json"] and encode(identity) == encode(INPUTS),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["required"],
        "avoid": digest,
        "skip": tip["skip"],
        "forecast_rejected": tip["forecast_rejected"],
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
