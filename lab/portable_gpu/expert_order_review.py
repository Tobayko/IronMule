"""Audit generated CUDA object code and recompute all logical cache comparisons.

There is no GPU runtime in this reader. The build receipts attest only the
isolated compilation and host checks. Device behavior remains unknown.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import cuda_check
from . import dream_device284 as device
from . import dream_image129 as package
from . import expert_order_build as builder
from . import expert_order_cuda as code
from . import expert_order_emit as emit
from . import expert_order_search as search
from . import expert_order_study as study
from .dream_match import need

ROOT = Path(__file__).with_name("results")
MAPS = ROOT / "q4k-expert-order-maps-20270101.json"
DATA = ROOT / "q4k-expert-order-20270101.json"
MODEL = "eb6d6ef1533ddce590f37cb4d86f1fba54997ddefc551870938843139323d2d2"
INITIAL = "75c6b1e3b2be40a38340635a83b4c31f689ad189b0a4ea8bb737ae8a1eec8f27"
PIN = "f23bd4c5aacf7b313c77394dbe2017a39770f11ca3085bebbe4753bcf8a7dc16"
ENTRY = "_ZN8im_order13mm_ids_helperILi8EEEvPKiPiS3_P25ggml_cuda_mm_id_tile_speciii5uint3iibi"


def native(obj, log, pin):
    """Unpack only a single native SM86 image and its matching PTX target."""
    need(sha(log) == pin["log"] and sha(obj) == pin["object"] and len(obj) == pin["bytes"], "producer receipt")
    payload = package.sections(obj)[1][package.FAT][-1]
    need(struct.unpack_from("<IHHQ", payload) == (0xBA55ED50, 1, 16, len(payload) - 16), "fatbin size")
    kind, version, header, size = struct.unpack_from("<HHIQ", payload, 16)
    end = 80 + size
    need((kind, version, header) == (2, 257, 64) and 80 < end < len(payload) - 80
         and struct.unpack_from("<I", payload, 44)[0] == 86
         and struct.unpack_from("<HHIQ", payload, end) == (1, 257, 80, len(payload) - end - 80)
         and struct.unpack_from("<I", payload, end + 28)[0] == 86, "unexpected targets")
    cubin = payload[80:end]
    cuda_check._check_cubin(cubin, 86)
    return payload, cubin


def image(obj, log, pin, *, entry=ENTRY):
    """Match the actual specialization in the native object, not just a path or PTX."""
    payload, cubin = native(obj, log, pin)
    text = [(name, info >> 24, body) for name, _, info, body in device._sections(cubin)
            if name.startswith(".text.")]
    output = log.decode()
    registers = re.findall(r"Used (\d+) registers", output)
    need(len(text) == 1 and text[0][0] == ".text." + entry and len(text[0][2]) % 16 == 0 and text[0][2]
         and output.count("Compiling entry function") == 1
         and f"Compiling entry function '{entry}' for 'sm_86'" in output
         and "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in output
         and registers == [str(text[0][1])], "native specialization")
    return {"text_bytes": len(text[0][2]), "text": sha(text[0][2]), "registers": text[0][1],
            "fatbin": sha(payload), "cubin": sha(cubin), "spills": 0, "architecture": 86}


def verify_build(tree, folder, groups, trained):
    files = code.sources(tree)
    parent = files[code.PRODUCER]
    host = files[code.DISPATCH]
    raw = (folder / "build.json").read_bytes()
    receipt = json.loads(raw)
    need(encode(receipt) == raw and (trained or sha(raw) == INITIAL), "build anchor")
    samples = study.cases(groups)
    harness = builder.cpu_source(parent)
    arms = code.ARMS
    if trained:
        rule = emit.select(groups)
        need(receipt["training"] == emit.PLAN, "unfrozen rule")
        harness = emit.harness(harness, rule)
        samples += emit.cases()
        arms = ("trained",)
    need(set(receipt["arms"]) == set(arms) and receipt["inputs"] == sha(samples)
         and receipt["groups"] == sha(encode(groups)) == builder.GROUPS
         and receipt["program"] == sha(harness) and (folder / "check.cpp").read_bytes() == harness
         and receipt["compiler"] == builder.TOOLS and receipt["cxx"] == builder.CXX
         and all(receipt[k] is False for k in (*study.DENY, "linked", "invoked")), "invalid build")
    result = {}
    for arm in arms:
        item = receipt["arms"][arm]
        source = emit.cuda(parent, host, rule) if trained else code.generate(parent, host, arm)
        need(item["source"] == sha(source), "changed source")
        result[arm] = image((folder / f"{arm}.o").read_bytes(), (folder / f"{arm}.log").read_bytes(), item)
    return {"receipt": receipt, "images": result}


def collect(tree, inputs, initial, trained):
    groups = study.collect(inputs)
    first = verify_build(tree, initial, groups, False)
    last = verify_build(tree, trained, groups, True)
    symbols = [entry["text"] for stage in (first, last) for entry in stage["images"].values()]
    need(len(set(symbols)) == 3, "aliased device code")
    return {"baseline": first, "search": last, **study.DENY}


def reproduce(groups):
    need(sha(encode(groups)) == builder.GROUPS, "changed routing maps")
    model = study.evaluate(groups)
    need(sha(encode(model)) == MODEL, "original projection")
    frozen = search.train({k: groups[k] for k in search.TRAIN})
    trial = search.evaluate(groups, frozen, emit.PLAN)
    need(sha(encode(trial)) == emit.OUTCOME, "changed evaluation")
    return {"initial": model, "frozen": frozen, "evaluation": trial}


def read(path, digest):
    need(not path.is_symlink() and path.is_file() and path.stat().st_size <= 1 << 20, "receipt file")
    raw = path.read_bytes()
    need(sha(raw) == digest, "evidence digest")
    data = json.loads(raw)
    need(encode(data) == raw, "noncanonical evidence")
    return data


def audit():
    """Recompute every archived and synthetic example from the public inputs."""
    data = read(DATA, PIN)
    repeat = reproduce(read(MAPS, builder.GROUPS))
    for key, value in repeat.items():
        need(encode(data[key]) == encode(value), "simulation drift")
    return data


def brief(report):
    models = report["initial"]["scenarios"]
    check = report["evaluation"]
    images = {**report["baseline"]["images"], **report["search"]["images"]}
    return {
        "scope": "Compiled SM86 producers and simulated slab reuse. No GPU execution.",
        "receipt": PIN, "rule": report["frozen"]["selected"], "outcome": check["next"],
        "archive_maps": sum(x["maps"] for x in models.values()),
        "synthetic_maps": check["synthetic_maps"],
        "archive_regressions": {
            "adjacent": sum(x["regressions"] for x in models.values()),
            "trained": sum(check["scenarios"][k]["regressions"] for k in models),
        },
        "synthetic_regressions": {
            "adjacent": sum(x["regressions"] for x in check["unchanged_adjacent"].values()),
            "trained": sum(check["scenarios"][k]["regressions"] for k in search.FAMILIES),
        },
        "image_bytes": {k: v["text_bytes"] for k, v in images.items()},
        "map_by_schedule_by_capacity": len(cache_cases()), **study.DENY,
    }


def cache_cases():
    return [(s, k) for s in study.cache.SCHEDULES for k in study.cache.CAPACITIES]


if __name__ == "__main__":
    print(json.dumps(brief(audit()), indent=2, allow_nan=False, sort_keys=True))
