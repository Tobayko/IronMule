"""Reconstitute every byte of the offline pipeline treatment.

Keep all predecessor toolchain and isolation decisions. Permit one
generated header, one constant preprocessor name and no other variation.
No constructor here shells out to a tool or opens a device.
"""

import json

from ironmule._experience_store import encode, sha

from . import dream_pipeline440 as gen
from . import dream_warp433_build as old
from . import dream_warp439_memory as prior
from .dream_match import need

PROTOCOL = "4f3f5a45e5503644c417e9f9c6d268d0290c357f389cc95eb4e27f8707543296"
HEADER = old.HEADER
production_inputs = old.production_inputs
description = old.description
MATERIAL = old.MATERIAL | {
    k: prior.PINS[k]
    for k in (
        "begin433.json",
        "attest436.json",
        "protocol432.md",
        "decision438.md",
        "future438.md",
        "next438.json",
        "catalog432.json",
    )
}


def contract(raw):
    need(
        sha(raw["protocol440.md"]) == PROTOCOL
        and all(sha(raw[k]) == v for k, v in MATERIAL.items()),
        "wrong pipeline inputs",
    )
    return old.contract(raw)


def arguments(raw):
    contract(raw)
    recipe = old.arguments(raw)
    original = b"-D" + old.gen.MARKER.encode("ascii") + b"=1"
    encoded = encode(recipe)
    need(
        encoded.count(original) == 2 and gen.MARKER.encode() not in encoded,
        "unexpected compilation flags",
    )
    return json.loads(
        encoded.replace(original, b"-D" + gen.MARKER.encode("ascii") + b"=1")
    )


def verify(data, raw):
    old.verify(data, raw)
    need(encode(data) + b"\n" == raw["catalog432.json"], "different offline material")
    for row in json.loads(raw["begin433.json"])["sources"].values():
        need(
            sha(encode(data | {HEADER: row["header"]})) == row["sources"],
            "foreign parent",
        )


def catalog(stock, raw):
    data = {name: sha(content) for name, content in stock.items()}
    verify(data, raw)
    return data


def certified(raw):
    contract(raw)
    attestation = json.loads(raw["attest436.json"])
    policy = json.loads(raw["next438.json"])
    need(
        not any(
            policy[k]
            for k in (
                "activation_allowed",
                "device_execution",
                "launch_authorized",
                "g2",
                "training_labels",
                "compiled",
                "usd",
            )
        )
        and policy["elapsed_ns"] is None
        and sha(encode(attestation)) == policy["parent"]
        and len(policy["contrasts"]) == 17,
        "previous result is not a design",
    )
    return attestation, policy


def propose(stock, raw):
    catalog(stock, raw)
    log, policy = certified(raw)
    steps = arguments(raw)
    headers = gen.program(stock[HEADER], raw, log, policy)
    units = {k: description(stock | {HEADER: v}, steps) for k, v in headers.items()}
    parent = policy["selection"]["for_followup_only"]
    source = json.loads(raw["begin433.json"])["sources"][parent]["header"]
    need(
        len(units) == len({u["sources"] for u in units.values()}) == 14
        and len({u["header"] for u in units.values()} | {source, sha(stock[HEADER])})
        == 16,
        "empty or duplicate treatment",
    )
    return (
        policy,
        contract(raw)
        | {
            "sources": units,
            "study": PROTOCOL,
            "policy": sha(raw["next438.json"]),
            "control": source,
            "parent": parent,
        },
        steps,
    )


def rebuild(stock, raw, policy, plan, arm):
    need(arm in gen.ARMS, "unknown pipeline arm")
    catalog(stock, raw)
    log, expected = certified(raw)
    need(encode(expected) == encode(policy), "policy substitution")
    parent, source = gen.input_program(stock[HEADER], raw, log, policy)
    route = gen.path(arm)
    recipe = policy["isolated_candidates"][arm]
    need(
        route.allocation == recipe["allocation"]
        and sha(encode(route.schedule())) == recipe["program"],
        "wrong memory plan",
    )
    header = gen._lower(source, parent, arm)
    files = stock | {HEADER: header}
    steps = arguments(raw)
    need(
        encode(plan["sources"][arm]) == encode(description(files, steps))
        and set(plan["sources"]) == set(gen.ARMS)
        and plan["study"] == PROTOCOL
        and plan["policy"] == sha(raw["next438.json"])
        and plan["parent"] == parent
        and plan["control"] == sha(source)
        and all(plan[k] == v for k, v in contract(raw).items()),
        "changed trial",
    )
    return files, steps
