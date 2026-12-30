"""Keep real selection clocks distinct from offline code and simulated receipts."""

import zlib
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_mirror207 as fixture
from . import dream_observe205 as timeline
from . import dream_observe206 as native
from . import dream_support204_memory as prior
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
PARENT = "9dd857b82bbb7c912c0c7880de2aa429ac37bf0d489ac6f601224bf8c8703c02"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in (
        "repair203.json",
        "reference.json",
        "device173.json",
        "source201.json",
        "ranks201.bin",
    )
}
PINS = {
    "pre205.md": "22b6560bf922aa5cc412c830f23b093a47c629aabeb1b526731fafa38d3a52d6",
    "lesson204.json": "261e77a1448bc1072f15d9fbbeb3a7ed209f20e7f8fece450e9122ea02a2b604",
    "costs205.z": "a85b401e62f48c85f5476551519f6a8bbe949dc1b685fdb7e897ea1feca25557",
    "times205.json": "b8f349d814627d4a6e5f30e401143957815bd665effcf5f22c38046ca3e12bd9",
    "sensitivity205.json": "8db1832d774feabd82b5710f191582f245ed2ed56a655d3927e2f375e4fdd14d",
    "compiling.json": "f9fa6822b5ec4f0ca94b6e46f1656c914ce96825c345937ee4e4e584102afb45",
    "commands206.json": "df982ee285adfdffadd753c61fd9ccc5508ac0d71fb821086e79478a1641c775",
    "cuda206.json": "9062cb13991668343f6bfd8b72ba0d5b197304b83580dd9515f7a97a4a8bd959",
    "machine206.json": "f75a417314ff2ea12b38aa8da620114ba45a6911a5eefbbb6d16f2664e0c389b",
    "ptx206.z": "543cc9fa325a622dade90e27f8bd6dc0ed5986a8a50cc7446323472f6bb6a12b",
    "begin206.json": "a33b044474855d20f91102364d58980885d88f95f74de35a57a65b4adb9d5385",
    "host206.json": "53bb06832f713078bf9e36247b423bf548e4c81ab044725d3c41765ad299857c",
    "mirror206.z": "31dd0c1eaeef0bceb8087a92bff3f1717f9e1f6e14dbeed1c54f9ab751ebaf2e",
    "simulation207.json": "a61fac83f978120dd57786e731f7dc0dc7ac333d189709d952bf1410742a7c0c",
    "acquisition207.json": "518521d5329c297320645f07288f693cbb2da15b400cfb13824b4fbb761f654b",
}
OTHER = {
    "lab/portable_gpu/dream_observe206.cuh": "c369e3122f36726a46a61971d5aeecd3d1970f8f2f51577d9d773bf100e11dc8",
    "lab/portable_gpu/dream_observe206_host.cpp": "b3899599345b4d039439a41ed16e0027d41452c502ff52ac5ee64c008db36eda",
    "tests/engine/test_dream_observe205.py": "25c43783bc68f55c213d3e3925cdd2d6404294f39fa245f12369e77a8d0c7504",
    "tests/engine/test_dream_collect207.py": "fb6e0dc7994bcd19d7430314a6bc3995235028ad2a67643fb1ba3b8067ae3de7",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def build_checks(raw):
    def parse(name):
        return source.PARSE(raw[name + ".json"])

    cuda = parse("cuda206")
    pre = parse("compiling")
    early = cuda["early"]
    need(
        all(cuda[k] == v for k, v in pre.items())
        and not cuda["graph_enabled"]
        and not cuda["device_execution"]
        and cuda["header"] == native.PIN
        and sha(encode(parse("commands206"))) == cuda["commands"]
        and cuda["slots"] == list(range(78))
        and cuda["templates"] == ["false", "true"]
        and len(cuda["artifacts"]) == 5
        and early["checks"] == [f"{i},[0],0,0" for i in range(15)] + ["15,[-9],0,0"]
        and len(early["compile_ns"]) == 14
        and min(early["compile_ns"]) > 0
        and early["first_host_build_rejected"]
        and len(cuda["stages"]) == 6
        and all(s[1] > 0 and s[2:4] == [[0], sha(b"")] for s in cuda["stages"]),
        "incomplete build",
    )
    parts = source.PARSE(zlib.decompress(raw["ptx206.z"]))
    report = {}
    for part in parts:
        name = part.split("(")[0]
        record = {
            "magic": part.count(str(0x494D00CE)),
            "tag": part.count(str(0x54000000)),
            "stores": part.count("st.global"),
            "digest": sha(part.encode()),
        }
        need(
            name not in report
            and record["magic"] == record["tag"] == int("Lb0" in name),
            "missing store tag",
        )
        report[name] = record
    need(
        len(report) == 2
        and report == parse("machine206")
        and sum(v["magic"] for v in report.values()) == 1,
        "wrong templates",
    )
    host = parse("host206")
    plan = parse("begin206")
    data, expected = fixture.vectors(raw["ranks201.bin"], parse("source201"))
    actual = zlib.decompress(raw["mirror206.z"])
    need(
        host["source"]
        == plan["source"]
        == OTHER["lab/portable_gpu/dream_observe206_host.cpp"]
        and plan["header"] == native.PIN
        and host["data"] == plan["input"] == sha(data)
        and actual == expected
        and host["actual"] == host["expected"] == plan["expected"] == sha(actual)
        and len(actual) == host["bytes"]
        and host["isolated"]
        and not host["device_execution"]
        and host["sanitizers"] == ["undefined", "bounds"]
        and host["decoded"] == fixture.scalar(actual)
        and len(host["stages"]) == 4
        and plan["args"] == [row["cmd"] for row in host["stages"]]
        and all(
            row["ns"] > 0
            and row["status"] == 0
            and row["children"] == [0]
            and row["stderr"] == sha(b"")
            for row in host["stages"]
        ),
        "incomplete scalar result",
    )
    return host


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

    parent = parse("lesson204")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["required"]
        == "require_same_call_live_ranks_clocks_and_output_validation_before_time_attribution"
        and not any(parent[k] for k in p.plan.DENY)
        and parent["trial"] == INPUTS["repair203.json"],
        "stale diagnosis",
    )
    rows = source.PARSE(zlib.decompress(raw["costs205.z"]))
    times = parse("times205")
    scenarios = parse("sensitivity205")
    need(
        encode(times["by_width"])
        == encode({k: timeline.summarize(v) for k, v in rows.items()})
        and scenarios == {k: timeline.sensitivity(v) for k, v in rows.items()}
        and not any(
            times[k] for k in ("ranks_observed", "service_qualified", "cause_confirmed")
        ),
        "changed archive timing",
    )
    host = build_checks(raw)
    simulation = parse("simulation207")
    acquisition = parse("acquisition207")
    need(
        len(simulation) == 2
        and all(
            r["simulation"]
            and not r["device_execution_attested"]
            and not r["service_qualified"]
            and r["coverage"] == [39] * 6
            and len(r["deltas"]) == 4
            for r in simulation
        )
        and acquisition["simulation"]
        and acquisition["rejections"] == 5
        and not acquisition["device_execution"]
        and acquisition["role_count"] == 6,
        "invalid simulation",
    )
    return parent, times["by_width"], scenarios, host


def verify_archives(raw, profile, files):
    """External replay includes all archived launches and all simulated passes."""
    prior.verify_origin(raw, files)
    reference = raw["reference.json"]
    study = timeline.study(profile, reference, raw["device173.json"])
    need(
        encode(study.pop("rows")) == zlib.decompress(raw["costs205.z"])
        and encode(study) + b"\n" == raw["times205.json"],
        "different clock receipt",
    )
    simulated = [
        fixture.exercise(profile, reference, shape) for shape in fixture.cases.SHAPES
    ]
    acquire = fixture.acquisition(profile, reference)
    need(
        encode(simulated) + b"\n" == raw["simulation207.json"]
        and encode(acquire) + b"\n" == raw["acquisition207.json"],
        "different simulation",
    )


def diagnose(reports):
    parent, groups, scenarios, host = reports
    primary = groups["110"]
    count = sum(v["windows"] for v in groups.values())
    higher = {
        k: sum(v["stages"][k]["early_higher"] for v in groups.values())
        for k in timeline.STAGES
    }
    need(
        count == 76
        and primary["windows"] == 12
        and higher["up_matrix"] == higher["down_matrix"] == count,
        "incomplete stages",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["acquisition207.json"],
        "level": "archived_gpu_clocks_offline_build_scalar_packets_and_synthetic_sessions",
        "hypothesis": "expert_selection_duration_explains_the_early_matrix_gap",
        "observation": "matrix_penalty_in_every_window_selection_duration_too_small_to_explain_it",
        "early_higher": higher,
        "windows": count,
        "span110_ns": primary["span_ns"],
        "exposure110_ppm": {k: v["exposure_ppm"] for k, v in primary["stages"].items()},
        "scenario110": scenarios["110"],
        "scalar_bytes": host["bytes"],
        "isolated_only": True,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [
            *parent["skip"],
            "infer_routing_cost_from_selection_time_or_consumer_agreement",
        ],
        "unresolved": parent["unresolved"]
        + ["inline_overhead", "session_origin", "complete_graph_free_link"],
        "metric_deltas": None,
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "require_independent_backend_and_trace_attestation_before_live_attribution",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "observe208_memory",
        "observe205",
        "observe206",
        "observe207",
        "mirror207",
        "collect207",
        "support204_memory",
        "support201",
        "position189",
        "matched190",
        "framing194",
        "cohort193",
        "case194",
        "dual181",
        "dual182",
        "dual183",
        "device127",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "support204_lesson")
        proof = p.plan.record(db, "support204_evidence")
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
        for key in ("observe208_evidence", "observe208_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "observe208_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "observe208_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["acquisition207.json"] and encode(identity) == encode(INPUTS),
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
