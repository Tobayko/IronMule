"""Pin the candidate, its producer, its historical control and all flags."""

import json

from ironmule._experience_store import encode, sha

from . import dream_pairs480_cuda as gen
from . import dream_slots459_build as old
from . import dream_slots467_memory as lineage
from .dream_match import need

PROOF = [
    "begin418.json",
    "attest421.json",
    "policy417.json",
    "machine416.json",
    "protocol417.md",
    "policy410.json",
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
    "protocol410.md",
]
MATERIAL = (
    old.MATERIAL
    | {k: (lineage.INPUTS | lineage.PINS)[k] for k in PROOF}
    | {
        "protocol459.md": old.PROTOCOL,
        "begin459.json": "7e4e9739c6a651a85aa920312e9a04681aece010dd4599b9f080255f4b1f403a",
        "steps459.json": "2c3cb71833abaf6f66bcf5ffb54291a69892bc84764d08145ebab7fd90605bb0",
        "catalog459.json": "64f87ca036e33ca83f8d52fe10c8d029b2bbc300e65326b32dc5dccb82598a5a",
        "begin419b.json": "87b2012960e39b3096c3e763aa9771871ccc18e2ee5ae509a280d10e20da11dd",
        "native461.json": "7e53df5166cc9e50cffe18e61c83520de61e76fc4e3e83fd09d9cd136c99a1ff",
        "protocol480.md": "9728630a2a092af84ff1c40b15306db6131a5666bc1fa25704801fb24f04dee6",
        "transfer479.json": "dcdebef9a669d99e86fc1186dd48282bfa9e157d6dd442e07ddf3619eb5502c8",
        "freeze479.json": "5af8ff43dfa9964e8fc24ac147bf05d5f9644776b17c892edc2d0354261a3448",
        "fit479.json": "68591b465ca791429914ed2d21d0c793118e5b9d7ec294ff401eab3f6201f8b4",
        "fixed478.json": "6a41fd3561fcd5cdf4a67397859b726a986b607ecefacda1b6d8cada4176453d",
    }
)
HEADER = old.HEADER
WRITER = "src/ggml-cuda/mmid.cu"
INSTANTIATION = "src/ggml-cuda/template-instances/mmq-instance-q4_k.cu"
UNITS = gen.WRITERS + gen.ARMS
production_inputs = old.production_inputs
backend = old.backend


def contract(raw):
    need(all(sha(raw[k]) == v for k, v in MATERIAL.items()), "changed pair study input")
    trial = json.loads(raw["fit479.json"])
    transfer = json.loads(raw["transfer479.json"])
    need(
        trial["decision"] == "evaluate_offline"
        and trial["hypothesis"] == "suffix_2_1"
        and not transfer["all_shapes"]
        and not transfer["g2"]
        and not transfer["adopt"],
        "wrong stage",
    )
    return old.contract(raw)


def compile_steps(raw, writer):
    contract(raw)
    need(type(writer) is bool, "unknown build unit")
    commands = encode(old.arguments(raw))
    macro = b"-D" + gen.ORIGINAL.encode() + b"=1"
    flag = b"-D" + gen.MARKER.encode() + b"=1"
    need(
        commands + b"\n" == raw["steps459.json"]
        and commands.count(macro) == 2
        and flag not in commands,
        "unexpected previous flags",
    )
    result = commands.replace(macro, flag)
    if writer:
        need(result.count(INSTANTIATION.encode()) == 6, "wrong translation unit")
        result = result.replace(INSTANTIATION.encode(), WRITER.encode())
    return json.loads(result)


def parent(stock, raw):
    contract(raw)
    need(
        encode(old.catalog(stock, raw)) + b"\n" == raw["catalog459.json"],
        "different native sources",
    )
    _, headers = old.headers(stock[HEADER], raw)
    sources = json.loads(raw["begin459.json"])["sources"]
    need(
        set(headers) == set(sources)
        and all(sha(h) == sources[k]["header"] for k, h in headers.items()),
        "wrong J8 lineage",
    )
    body = headers["pj8x0"]
    need(
        old.description(stock | {HEADER: body}, old.arguments(raw)) == sources["pj8x0"]
        and sha(body) == gen.PARENT
        and sha(stock[WRITER]) == gen.PRODUCER,
        "wrong gate or producer",
    )
    return body


def render(parent_header, writer, arm):
    need(type(arm) is str and arm in UNITS, "unknown unit")
    if arm in gen.WRITERS:
        return WRITER, gen.writer(writer, arm)
    return HEADER, gen.lower(parent_header, arm)


def propose(stock, raw):
    body = parent(stock, raw)
    recipes = {k: compile_steps(raw, k == "writer") for k in ("writer", "reader")}
    table = {}
    catalog = {k: sha(v) for k, v in stock.items()}
    for arm in UNITS:
        path, source = render(body, stock[WRITER], arm)
        kind = "writer" if path == WRITER else "reader"
        table[arm] = {
            "file": path,
            "kind": kind,
            "program": sha(source),
            "sources": sha(encode(catalog | {path: sha(source)})),
            "recipe": sha(encode(recipes[kind])),
            "partner": None
            if kind == "writer"
            else "tagged"
            if arm.startswith("t")
            else "untagged",
        }
    need(len({row["sources"] for row in table.values()}) == len(UNITS), "repeated unit")
    return contract(raw) | {
        "study": MATERIAL["protocol480.md"],
        "original": gen.PARENT,
        "writer": gen.PRODUCER,
        "pairing": "suffix_2_1",
        "inputs": sha(encode(MATERIAL)),
        "sources": table,
        "order": list(UNITS),
        "device": False,
        "promote": False,
        "adopt": False,
    }, recipes


def rebuild(stock, raw, plan, arm):
    need(type(arm) is str and arm in UNITS, "unregistered build")
    clean, steps = propose(stock, raw)
    need(encode(plan) == encode(clean), "unsealed source or recipe")
    path, source = render(parent(stock, raw), stock[WRITER], arm)
    return stock | {path: source}, steps[clean["sources"][arm]["kind"]]
