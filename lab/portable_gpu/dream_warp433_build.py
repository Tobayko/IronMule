"""Prepare a closed Q4 experiment for an external isolated compiler.

Only the generated header changes. The compiler, exact base tree, arguments,
driver, controls and namespace runner remain pinned to the earlier builds.
This module constructs evidence and byte strings. It never evaluates source,
executes a process or reads configuration from a candidate.
"""

import json
from pathlib import PurePosixPath

from ironmule._experience_store import encode, sha

from . import dream_warp433 as gen
from . import dream_witness_backend as backend
from .dream_match import need

MATERIAL = {
    "begin293.json": "1b790cddeee6121082c8b6143602c2395d82bd3d0138cc301406043f5de2e082",
    "steps293.json": "80515da5a86d32dac7171913f8d28ed74ba72c18eabfacb0fcb58880e92dd7ec",
    "launch254.txt": "e31852cce8fea0559e6919c0260435b1641522358e1ddd2c4ce6a4c261940f34",
    "direct251.py": "ea4ae8d9ac82ff6a369a4abd94abb4069a38508fe0f20fa81e37ea87fe059f98",
    "expected414.json": "dfb34f8690a07029dd29d49be10f94e7d7ceaa0122e386cf85720ad95968b957",
    "unused410.json": "e91d8ddaa794ebf0c408ba585316e1c9564820472258b542104d722c8f6f07d7",
}
HEADER = "src/ggml-cuda/mmq.cuh"


def contract(raw):
    need(all(sha(raw[k]) == d for k, d in MATERIAL.items()), "changed offline inputs")
    baseline = json.loads(raw["begin293.json"])
    need(
        baseline["launcher"] == MATERIAL["launch254.txt"]
        and baseline["supervisor"] == MATERIAL["direct251.py"],
        "wrong compiler guard",
    )
    return {k: baseline[k] for k in ("launcher", "supervisor", "toolchain", "stock")}


def arguments(raw):
    contract(raw)
    marker = b"-DIRONMULE_V293_OFFLINE=1"
    template = raw["steps293.json"]
    need(template.count(marker) == 2, "conditional compilation drift")
    return json.loads(
        template.replace(marker, b"-D" + gen.MARKER.encode("ascii") + b"=1")
    )


def production_inputs(native, base):
    # The backend authenticates and synthesizes the complete control sources.
    files = backend.base.generate(native, base)
    _, _, names = json.loads(files.pop("plan"))
    del files["compile129.py"]
    need(
        names[4] == "template-instances/mmq-instance-q4_k.cu"
        and all(
            str(PurePosixPath(k)) == k
            and ".." not in PurePosixPath(k).parts
            and not PurePosixPath(k).is_absolute()
            and k not in ("", ".")
            for k in files
        ),
        "unsafe material",
    )
    return files


def sources(stock, raw, policy, arm):
    need(
        arm in gen.planner.ARMS and sha(stock[HEADER]) == contract(raw)["stock"],
        "wrong specialization",
    )
    changed = gen.generate(stock[HEADER], raw, policy, arm)
    need(changed != stock[HEADER], "empty change")
    return stock | {HEADER: changed}


def description(files, recipe):
    return {
        "sources": sha(encode({k: sha(v) for k, v in files.items()})),
        "recipe": sha(encode(recipe)),
        "header": sha(files[HEADER]),
    }


def propose(stock, raw):
    meta = contract(raw)
    design = gen.planner.plan(raw)
    steps = arguments(raw)
    units = {
        k: description(sources(stock, raw, design, k), steps) for k in gen.planner.ARMS
    }
    need(
        len(units) == len({u["sources"] for u in units.values()}) == 10
        and len(
            {u["header"] for u in units.values()}
            | {u["source"] for u in design["parents"].values()}
        )
        == 12,
        "duplicate treatment",
    )
    return (
        design,
        meta
        | {
            "sources": units,
            "study": design["protocol"],
            "policy": sha(encode(design) + b"\n"),
        },
        steps,
    )


def rebuild(stock, raw, policy, plan, arm):
    steps = arguments(raw)
    files = sources(stock, raw, policy, arm)
    need(
        encode(plan["sources"][arm]) == encode(description(files, steps))
        and plan["study"] == policy["protocol"]
        and plan["policy"] == sha(encode(policy) + b"\n")
        and all(plan[k] == v for k, v in contract(raw).items()),
        "unfrozen compilation",
    )
    return files, steps


def catalog(stock, raw):
    data = {name: sha(content) for name, content in stock.items()}
    verify(data, raw)
    return data


def verify(data, raw):
    """Prove the untouched sources by reconstructing three prior tree digests."""
    need(
        type(data) is dict
        and len(data) == 278
        and data[HEADER] == contract(raw)["stock"],
        "wrong Q4 source tree",
    )
    need(
        sha(raw["begin418.json"]) == gen.planner.LINKS["begin418.json"],
        "different predecessor",
    )
    for run, names in (
        ("begin293.json", ("wide",)),
        ("begin418.json", gen.planner.PARENTS),
    ):
        for name in names:
            ref = json.loads(raw[run])["sources"][name]
            need(
                sha(encode(data | {HEADER: ref["header"]})) == ref["sources"],
                "change outside the header",
            )
