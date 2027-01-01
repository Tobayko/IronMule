"""Verify the generated host, collector and isolated SM86 builds in place.

Only the redacted receipts leave this sandbox. Machine code is parsed as
data. An object proves compilation and resource counts, never execution.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import expert_fold_parity as parity
from . import expert_order_review as prior
from .dream_match import need

joint = parity.joint
base = joint.base
ENTRY = "_Z14im_expert_foldILi16EEvPKcS1_PKiS3_PK25ggml_cuda_mm_id_tile_specPfi11ggml_glu_opf"
PINS = {
    "grid": "d175af0720d74f92314e262422536d0b0dc456073bf1e7c6f768705d130a2351",
    "placement": "7aea19c42213ef861f03bab71446dd65cd5c51e72c57487fd7aae9441c069eb8",
    "parity": "7b9fdb3e1f0e8243e9713f3b236ca792d6d20a2c554dd90f7ce851eb0efc0266",
}


def read(file, digest):
    need(file.is_file() and not file.is_symlink() and file.stat().st_size <= 2 << 20, "receipt size")
    raw = file.read_bytes()
    need(sha(raw) == digest, "receipt digest")
    return raw


def images(folder, name, pin):
    obj = read(folder / (name + ".o"), pin["object"])
    log = read(folder / (name + ".log"), pin["log"])
    payload, cubin = prior.native(obj, log, pin)
    bodies = {}
    for symbol, _, info, data in prior.device._sections(cubin):
        if not symbol.startswith(".text."):
            continue
        key = symbol[6:]
        need(key not in bodies and data and not len(data) % 16, "native text")
        bodies[key] = {"text": sha(data), "bytes": len(data), "registers": info >> 24}
    expected = set() if name == "original" else {ENTRY}
    if name in (*joint.MODES, parity.ARM, "fold_subset"):
        expected.add(prior.ENTRY)
    names = re.findall(r"Compiling entry function '([^']+)' for 'sm_86'", log.decode())
    registers = re.findall(rb"Used (\d+) registers", log)
    zero = b"0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
    need(set(names) == set(bodies) == expected and len(names) == len(expected)
         and log.count(zero) == len(expected) and log.count(b"Compiling entry function") == len(expected)
         and [int(x) for x in registers] == [bodies[k]["registers"] for k in names], "entry or resource drift")
    return {"fatbin": sha(payload), "cubin": sha(cubin), "entries": bodies, "spills": 0, "architecture": 86}


def verify(tree: Path, folder: Path, group: str):
    data = json.loads(read(folder / "build.json", PINS[group]))
    files = joint.code.sources(tree)
    rows = base.samples()
    rule = None
    if group == "grid":
        modes = base.gen.MODES
    else:
        rows.extend(joint.cross.synthetic())
        if group == "parity":
            rows += parity.fresh()
            modes = (parity.ARM,)
        else:
            rule = joint.cross.rule()
            modes = joint.MODES
    need(data["compiler"] == base.tools.TOOLS and data["cxx"] == base.tools.CXX
         and set(modes) == set(data["arms"]) and data["inputs"] == sha(base.cases(rows)), "wrong build")
    result = {}
    for mode in modes:
        arm = data["arms"][mode]
        if group == "grid":
            source = base.gen.generate(files, mode)
            program = base.harness(files)
            record = data
        else:
            strategy = parity if group == "parity" else joint
            source = strategy.source(files, mode, rule)
            program = strategy.scalar(files, mode, rule)
            record = arm
        need(sha(program) == record["program"] and sha(source) == arm["source"] and
             arm["flags"] == base.tools.compile_flags(base.gen.MACRO, base.OUTPUT, mode + ".o") and
             record["check"]["assignments"] == 6 * 511 + len(rows) and
             record["check"]["candidate_lanes"] == record["check"]["original_lanes"], "compiler inputs")
        result[mode] = images(folder, mode, arm)
    return {"record": data, "code": result}


def check_union(reports):
    need(set(reports) == set(PINS), "incomplete build set")
    records = {}
    for group, pin in PINS.items():
        data = reports[group]["record"]
        need(sha(encode(data)) == pin and set(data["arms"]) == set(reports[group]["code"]), "build receipt drift")
        for mode, image in reports[group]["code"].items():
            need(mode not in records and image["spills"] == 0 and image["architecture"] == 86, "device target")
            records[mode] = image["entries"]
    need(records["original"] == {} and records["wide"][ENTRY] != records["fold"][ENTRY], "ablation")
    need(all(records[x][ENTRY] == records["fold"][ENTRY] for x in (*joint.MODES, parity.ARM)),
         "consumer changed with producer")
    need(len({records[x][prior.ENTRY]["text"] for x in (*joint.MODES, parity.ARM)}) == 3, "aliased producers")
    return records
