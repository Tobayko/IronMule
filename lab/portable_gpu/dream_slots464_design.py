"""Commit every SM86 intervention and operand before starting a replay."""

import zlib
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_slots463_checks as pre
from . import dream_slots464_faults as inject
from .dream_match import need

tr = inject.tr
proof = pre.proof
gen = tr.gen
get = proof.get
same = proof.same
PROTOCOL = "22d49f2c38c64b34032f6e139a6ecbb3600d0cd5391b35791ef142c23309814f"


def tags(programs, probes):
    for k in pre.SAMPLES:
        yield "arith" + k, k, 0, programs[k].code, "marker"
    for k in gen.ARMS:
        yield "edge" + k, k, 4, programs[k].code, "stress"
    for name, (spec, blob) in probes.items():
        yield "bad" + name, spec["arm"], spec["index"], blob, name
    for k in gen.ARMS:
        for i in range(4):
            yield "whole" + k + str(i), k, i, programs[k].code, None


def settings(raw):
    need(sha(raw["protocol464.md"]) == PROTOCOL, "unknown study")
    source = tr.body.sources()
    enum = source["main.cpp"].decode("ascii").split("enum SOp : H {")[1].split("}")[0]
    same([name.strip() for name in enum.split(",")], tr.si.OPS)
    return {
        "protocol": PROTOCOL,
        "reader": {
            module.__name__: sha(Path(module.__file__).read_bytes())
            for module in (tr, tr.body, tr.si, tr.contract, inject, pre)
        },
        "launch": sha(raw["numeric464.py"]),
        "inputs": sha(Path(__file__).read_bytes()),
        "supervisor": sha(raw["direct251.py"]),
        "syntax": sha(raw["begin419b.json"]),
        "comparison": sha(raw["result463.json"]),
        "reference": sha(raw["attest463.z"]),
        "source": {k: sha(v) for k, v in source.items()},
        "width": 8,
        "device": False,
        "service": False,
        "activation_checked": False,
    }


def plan(raw):
    before = get(raw, "result463")
    need(
        before["values"] == 7094272 and before["workers"] == 77 and not before["adopt"],
        "PTX incomplete",
    )
    ref = pre.reference(raw)
    panel, answer = tr.contract.marker(8)
    programs = {}
    descriptions = {}
    for arm in gen.ARMS:
        info = get(raw, "asm-" + arm)
        image = info["image"]
        text = proof.text(raw["sass-" + arm + ".z"], 512 << 10)
        need(
            sha(text) == info["step"]["stdout"] and image["section"] == gen.symbol(arm),
            "different listing",
        )
        p = tr.decode(text, image, arm)
        captures = tr.masks(p, arm)
        programs[arm] = p
        descriptions[arm] = {
            "program": p.report(),
            "record": sha(text),
            "code": image["code"],
            "image": image["image"],
            "step": tr.period(arm),
            "copies": [list(x) for x in sorted(captures.items())],
        }
    negatives = list(inject.probes(programs))
    probes = {name: (spec, blob) for name, spec, blob in negatives}
    need(
        len(negatives) == len(probes) >= 17
        and len({sha(blob) for _, blob in probes.values()}) == len(probes),
        "repeated probe",
    )
    order = [s[0] for s in tags(programs, probes)]
    need(
        len(order) == len(set(order)) == 84 + len(probes)
        and all(tag.isalnum() and len(tag) <= 32 for tag in order),
        "wrong schedule",
    )
    cases = tr.contract.descriptors(8)
    design = {
        **settings(raw),
        "order": order,
        "inputs_by_arm": descriptions,
        "spec": ref,
        "mutations": {name: spec for name, (spec, _) in probes.items()},
        "marker": list(pre.SAMPLES),
        "parts": 4,
        "descriptors": {
            "cases": len(cases),
            "payload": sha(panel),
            "answer": sha(answer),
            "output_bytes": len(answer),
            "catalog": sha(encode(cases)),
        },
    }
    return programs, probes, design


def expected(design, arm, idx, mode):
    old = gen.ancestor(arm)
    reference = design["spec"]
    if idx == 4:
        desc = design["descriptors"]
        return desc["output_bytes"], desc["answer"], tr.contract.address_counts(old)
    if mode == "marker":
        count = sum(reference["columns"][:24])
        return (
            4096 * count,
            reference["arithmetic"],
            tr.ptx.expected(old, reference["columns"], 0),
        )
    p = reference["main"]
    a, b, wanted = p["parts"][idx]
    return b - a, wanted, tr.ptx.expected(old, p["columns"], idx)


def pack(report, p):
    need(type(report) is bytes and len(report) == tr.contract.extent(p), "wrong trace")
    blob = zlib.compress(report, 9)
    need(tr.contract.inflate(blob, len(report)) == report, "trace round trip")
    return blob.hex()


def unpack(report, p):
    length = tr.contract.extent(p)
    need(type(report) is str and 0 < len(report) <= length * 4, "unbounded record")
    return tr.contract.inflate(bytes.fromhex(report), length)


def body_limits(assembly):
    need(
        all(
            x in assembly
            for x in (
                b"__ubsan_handle",
                b"vpmaddubsw",
                b"sm86",
                b"exit-depth",
                b"body-count",
                b"period-exit",
                b"loop-entry",
            )
        ),
        "missing host obligations",
    )
    return sha(assembly)


def interval(meta, previous, duration):
    start, end = meta["start"], meta["end"]
    need(
        proof.index(start)
        and proof.index(end)
        and previous < start
        and end - start >= duration > 0,
        "invalid time order",
    )
    return end


def compiler(raw, docs, ledger, anchor):
    stages = docs["compile"]
    build = docs["built"]
    asm = proof.prior.prior._bound(raw["assembly464.z"])
    need(
        body_limits(asm) == build["asm"]
        and proof.digest(build["object"])
        and proof.digest(build["binary"])
        and build["source"] == sha(encode(docs["freeze"])),
        "different verifier",
    )
    args = get(raw, "begin419b")["args"]
    need(len(stages) == len(args) == 3, "wrong compilation stages")
    old = anchor
    for i, (job, argv) in enumerate(zip(stages, args, strict=True)):
        elapsed = ledger.accept(job["worker"], "check464cc" + str(i), argv)
        old = interval(job, old, elapsed)
    need(proof.index(build["end"]) and build["end"] > old, "uncommitted build")
    return build["end"]
