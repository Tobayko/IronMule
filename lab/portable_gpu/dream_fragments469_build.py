"""Offline-only SM86 build recipe for controlled J16 schedules."""

import json

from ironmule._experience_store import encode, sha

from . import dream_fragments469 as gen
from . import dream_slots459_build as previous
from .dream_match import need

old = previous.old
PROTOCOL = "24194a69e9e50b4a186068cb66e62882a9209be2469038261fa3a8f2b79947cc"
MATERIAL = previous.MATERIAL | {
    "protocol459.md": previous.PROTOCOL,
    "lesson467.json": gen.PARENT,
    "before468.json": gen.PRESSURE,
}
HEADER = previous.HEADER
production_inputs = previous.production_inputs
backend = previous.backend
catalog = previous.catalog
description = previous.description
parents = previous.parents


def contract(raw):
    need(
        sha(raw["protocol469.md"]) == PROTOCOL
        and all(sha(raw[k]) == v for k, v in MATERIAL.items()),
        "unbound fragment material",
    )
    return previous.contract(raw)


def arguments(raw):
    contract(raw)
    old_args = old.arguments(raw)
    encoded = encode(old_args)
    need(encoded + b"\n" == raw["steps440.json"], "different predecessor flags")
    marker = b"-D" + old.gen.MARKER.encode("ascii") + b"=1"
    new = b"-D" + gen.MARKER.encode("ascii") + b"=1"
    need(encoded.count(marker) == 2 and new not in encoded, "wrong command scope")
    return json.loads(encoded.replace(marker, new))


def headers(stock, raw):
    prior = parents(stock, raw)
    updated = {
        a: gen.lower(prior[gen.ancestor(a)], a, raw["before468.json"]) for a in gen.ARMS
    }
    need(
        len(
            set(map(sha, updated.values()))
            | set(map(sha, prior.values()))
            | {sha(stock)}
        )
        == 35,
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
        "parent": "fragments_of_pipeline449",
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
    changed = gen.lower(before[HEADER], arm, raw["before468.json"])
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
