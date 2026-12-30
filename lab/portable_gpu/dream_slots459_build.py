"""Verify the sole mutable translation unit against its V449 counterpart."""

import json

from ironmule._experience_store import encode, sha

from . import dream_pipeline440_build as old
from . import dream_pipeline449_memory as root
from . import dream_slots459 as gen
from .dream_match import need

PROTOCOL = "fa48580e47bccf271f9731434ba7bd485fb771259307aa440d1f96ebc42e7727"
MATERIAL = (
    old.MATERIAL
    | gen.ROOTS
    | {
        k: (root.INPUTS | root.PINS)[k]
        for k in (
            "begin440.json",
            "catalog440.json",
            "policy440.json",
            "protocol440.md",
            "steps440.json",
            "attest448.json",
            "attest446.json",
            "learning448.json",
            "exposure437.json",
            "expected414.json",
            "selector444.txt",
            "protocol444.md",
        )
    }
)
HEADER = old.HEADER
production_inputs = old.production_inputs
backend = old.old.backend
catalog = old.catalog
description = old.description


def contract(raw):
    need(
        sha(raw["protocol459.md"]) == PROTOCOL
        and all(sha(raw[k]) == v for k, v in MATERIAL.items()),
        "unrecognized contract",
    )
    return old.contract(raw)


def arguments(raw):
    contract(raw)
    old_args = old.arguments(raw)
    encoded = encode(old_args)
    need(encoded + b"\n" == raw["steps440.json"], "different predecessor flags")
    marker = b"-D" + old.gen.MARKER.encode("ascii") + b"=1"
    new = b"-D" + gen.MARKER.encode("ascii") + b"=1"
    need(encoded.count(marker) == 2 and new not in encoded, "wrong command scope")
    return json.loads(encoded.replace(marker, new))


def parents(stock, raw):
    """Regenerate the unmodified V449 headers before introducing a change."""
    contract(raw)
    attestation, policy = old.certified(raw)
    before = old.gen.program(stock, raw, attestation, policy)
    plan = json.loads(raw["begin440.json"])
    need(
        encode(policy) + b"\n" == raw["policy440.json"]
        and len(before) == 14
        and set(before) == set(plan["sources"])
        and all(sha(v) == plan["sources"][k]["header"] for k, v in before.items()),
        "wrong prior source",
    )
    return before


def headers(stock, raw):
    prior = parents(stock, raw)
    updated = {a: gen.lower(prior[gen.ancestor(a)], a) for a in gen.ARMS}
    need(
        len(
            set(map(sha, updated.values()))
            | set(map(sha, prior.values()))
            | {sha(stock)}
        )
        == 31,
        "empty treatment",
    )
    return prior, updated


def propose(stock, raw):
    need(
        encode(catalog(stock, raw)) + b"\n" == raw["catalog440.json"],
        "upstream changed",
    )
    policy = gen.recipe(raw)
    recipe = arguments(raw)
    original, changed = headers(stock[HEADER], raw)
    manifest = contract(raw) | {
        "study": PROTOCOL,
        "parent": "slots_of_pipeline449",
        "control": {a: sha(original[gen.ancestor(a)]) for a in changed},
        "policy": sha(encode(policy) + b"\n"),
        "sources": {
            a: description(stock | {HEADER: v}, recipe) for a, v in changed.items()
        },
    }
    return policy, manifest, recipe


def rebuild(stock, raw, policy, plan, arm):
    parent = gen.ancestor(arm)
    catalog(stock, raw)
    parameters = json.loads(raw["begin440.json"])
    before, _ = old.rebuild(
        stock, raw, json.loads(raw["policy440.json"]), parameters, parent
    )
    need(sha(before[HEADER]) == plan["control"][arm], "wrong arm ancestor")
    changed = gen.lower(before[HEADER], arm)
    files = stock | {HEADER: changed}
    recipe = arguments(raw)
    need(
        encode(policy) == encode(gen.recipe(raw))
        and plan["policy"] == sha(encode(policy) + b"\n")
        and plan["study"] == PROTOCOL
        and set(plan["sources"]) == set(gen.ARMS)
        and all(plan[k] == v for k, v in contract(raw).items())
        and encode(description(files, recipe)) == encode(plan["sources"][arm]),
        "translation unit changed",
    )
    return files, recipe
