"""Append a diagnostic lesson without training on synthetic routes or old timings."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_domain124_memory as prior
from . import dream_sim127 as sim
from .dream_match import need

p = prior.p
source = prior.source
wire = sim.wire
PARENT = "acd01d79f7a8f79290702a109dad287448ef8f9c989d825d8d3401c22754b3b1"
INPUTS = {"reference.json": wire.routes.REFERENCE}
PINS = {
    "pre125.md": "c9d0175497bb0d9af7bc5b552329ea10f23d14c049fcceb9ee2b39f9e06b6fe6",
    "backlog125.md": "65f3edad29b0c0b9b614e03cf8e45236c453b399f784245287e1d0057d25c678",
    "lesson124.json": "ec5b1cfd3bd6792f758a6e52fbff3d37005066181fc1e0d8aa0f668cdc999b42",
    "cuda125.json": "faecf9cdf720e466d7fadf4515a030853c191202a94977c1078fb70d33ef0350",
    "steps125.json": "a129131e4d0a9fe945b3e6d680662cf8af499c7df7a4c205d2fb9f243c62cd81",
    "host126.json": "a7075ff514b79f5d3e1591df7aa79e0596435fd0f500e3f24cb49866a15c3791",
    "host.log": "29310c5d8ac2d36bf7b6ce271706a6d7e41ebd6e0c7ed057d056e338a6eb4061",
    "controlled.log": "8f5bb20f6a2f521f5a89a82fcb687a0a4ee87e5da628eea20dcc841d57347fab",
    "simulation127.json": "39987e382b71b372f7d449fbd6bab5c61cae2a6e23a97fafec465bb2083be5e3",
    "legacy127.json": "b7c6a71613e7c0a80b09a41427f10456a5db5269a5d27d6aa1e6a9d3ce784602",
}
EXTERNAL = prior.EXTERNAL
DRIVER = Path(__file__).with_name("dream_capture125_host.cpp")


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    parent = source.PARSE(raw["lesson124.json"])
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["forecast_rejected"] is True
        and not any(parent[k] for k in p.plan.DENY),
        "missing previous veto",
    )
    unit = source.PARSE(raw["cuda125.json"])
    host = source.PARSE(raw["host126.json"])
    commands = source.PARSE(raw["steps125.json"])
    reference = raw["reference.json"]
    need(
        unit["input"] == wire.UNIT
        and unit["source"] == wire.routes._PINS
        and unit["header"] == host["header"] == wire.source.PIN
        and unit["commands"] == sha(encode(commands))
        and set(unit["artifact"]) == {"unit.o", "mmq.sm_86.cubin"}
        and not unit["graph_enabled"]
        and unit["deviceslots"] == list(range(39))
        and not unit["device_execution"],
        "staged CUDA receipt",
    )
    data, expected, items = sim.fixtures.host_check()
    need(
        host["source"] == sha(DRIVER.read_bytes())
        and host["samples"] == items
        and host["data"] == sha(data)
        and host["actual"] == host["expected"] == sha(expected)
        and host["bytes"] == len(expected) == 5337072
        and host["isolated"]
        and not host["device_execution"]
        and host["sanitizers"] == ["undefined", "bounds"],
        "C++ pack mismatch",
    )
    rehearsal = sim.describe(reference)
    archived = source.PARSE(raw["legacy127.json"])
    need(
        encode(rehearsal) + b"\n" == raw["simulation127.json"]
        and archived["source"] == wire.routes.PROFILE
        and archived["legacy_accepted"] is False
        and archived["launches"]
        == {"prefill": rehearsal["slots"], "decode": rehearsal["decode_excluded"]}
        and archived["matched_clocks"] == 0,
        "changed protocol or legacy join",
    )
    return unit, host, rehearsal, archived


def diagnose(reports):
    unit, host, rehearsal, archived = reports
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["simulation127.json"],
        "hypothesis": "expert_occupancy_may_explain_same_shape_timing_spread",
        "alternatives": [
            "clock_state",
            "observer_effect",
            "routing_order",
            "memory_locality",
        ],
        "counterexperiment": "hold_shape_and_destination_fixed_while_permuting_expert_labels",
        "required": "independently_authorized_mapping_with_linked_backend_and_observer_bias_controls",
        "source": unit["input"],
        "offline_build": unit["artifact"],
        "cpu_body_bytes": host["bytes"],
        "simulated": rehearsal,
        "archived": archived,
        "level": "hypothesis",
        "linked_backend": False,
        "device_execution": False,
        "matched_clock_count": 0,
        "forecast_rejected": True,
        "rank_update_allowed": False,
        "measurement_qualified": False,
        "cause_confirmed": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "domain124_memory",
        "capture125",
        "bind126",
        "trace126",
        "device127",
        "join127",
        "sim126",
        "sim127",
        "capture128_memory",
    )
    for f in (
        DRIVER,
        wire.source.HEADER,
        Path(wire.routes.__file__),
        Path(sim.trace.kernel.__file__),
    ):
        scope["lab/portable_gpu/" + f.name] = sha(f.read_bytes())
    with p.locked(store) as db:
        parent = p.plan.record(db, "domain124_lesson")
        proof = p.plan.record(db, "domain124_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS,
            "missing previous study",
        )
        tip = parent
        for key in ("capture128_evidence", "capture128_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "capture128_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "capture128_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["simulation127.json"] and encode(identity) == encode(INPUTS),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["required"],
        "avoid": digest,
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
