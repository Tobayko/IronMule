"""Collect every physical variant before posing another layout question."""

import json
import zlib

from ironmule._experience_store import encode, sha

from . import dream_matrix411 as gen
from . import dream_matrix416_reduce as reducer
from .dream_match import need

planner = gen.planner
m = reducer.m
ARMS = (planner.CONTROL, *planner.ARMS)


def plain(data):
    need(type(data) is bytes and 0 < len(data) <= 256 << 10, "bad compressed source")
    d = zlib.decompressobj()
    raw = d.decompress(data, (256 << 10) + 1)
    need(
        d.eof and len(raw) <= 256 << 10 and not d.unused_data and not d.unconsumed_tail,
        "unexpected trailing bytes",
    )
    return raw


def condition(assembly, ptx, image, config, symbol, origins):
    need(
        image["section"] == symbol
        and image["unchanged"] == 128
        and image["entry"] == sha(ptx)
        and ptx.startswith(b".entry " + symbol[6:].encode() + b"(")
        and type(image["registers"]) is int
        and 0 < image["registers"] <= 255,
        "wrong image",
    )
    need(
        ptx.count(b"mma.sync.") == 8
        and ptx.count(b"ldmatrix.") == 4 + config["rhs_matrix"]
        and ptx.count(b"cp.async.cg") == 5
        and ptx.count(b"cp.async.commit") == 1
        and ptx.count(b"cp.async.wait") == 1
        and b".local" not in ptx,
        "unsupported kernel signature",
    )
    need(
        assembly.endswith(b"\n")
        and b"\r" not in assembly
        and assembly.count(b"\n") == 1 + image["bytes"] // 8,
        "incomplete instruction data",
    )
    code = m.parse(assembly, image)
    physical = reducer.analyze(code, config)
    need(
        physical["coefficient_bits"] == origins
        and physical["terms"] == 32
        and physical["coordinates"] == 4,
        "different arithmetic",
    )
    model = physical["bank_model"]
    return {
        **physical,
        "instructions": len(code),
        "registers": image["registers"],
        "code": image["code"],
        "entry": image["entry"],
        "shared_waves": sum(d["waves"] for d in model.values()),
        "extra_bank_rounds": sum(d["extra_bank_rounds"] for d in model.values()),
        "estimated_latency": None,
        "qualified": False,
    }


def profile(raw):
    design = planner.plan(raw)
    need(encode(design) + b"\n" == raw["policy410.json"], "different design")
    ctrl = planner.CONTROL
    prior = json.loads(raw["attest296.json"])["static"][ctrl]
    images = {ctrl: json.loads(raw["images294.json"])["images"][ctrl]}
    for arm in planner.ARMS:
        receipt = json.loads(raw[f"asm-{arm}.json"])
        need(
            receipt["blocked"] is True
            and receipt["step"]["stdout"] == sha(plain(raw[f"sass-{arm}.z"])),
            "changed instruction monitor",
        )
        images[arm] = receipt["image"]
    need(
        len({x["code"] for x in images.values()}) == 8,
        "arms collapsed to identical code",
    )
    physical = {}
    for arm, image in images.items():
        key = gen.base.symbol(arm) if arm == ctrl else gen.symbol(arm)
        physical[arm] = condition(
            plain(raw[f"sass-{arm}.z"]),
            plain(raw[f"entry-{arm}.z"]),
            image,
            design["cases"][arm],
            key,
            prior["origins"],
        )
    need(
        physical[ctrl]["loop_sites"] == design["loop_sites"]
        and physical[ctrl]["registers"] == design["registers"],
        "different baseline",
    )
    return physical
