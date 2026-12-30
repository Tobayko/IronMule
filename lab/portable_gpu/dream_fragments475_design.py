"""Commit every SM86 intervention and operand before starting a replay."""

import base64
import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_fragments468_flow as pressure
from . import dream_fragments474_checks as pre
from . import dream_fragments474_restart as continuation
from . import dream_fragments475_faults as inject
from . import dream_fragments475_routes as routes
from . import dream_pipeline447_audit as original
from . import dream_slots464_design as old
from .dream_match import need

tr = inject.tr
proof = pre.proof
gen = tr.gen
get = proof.get
same = proof.same
PROTOCOL = "bf2e40b1568ef52ba6ef096d71256be6970cc044dca072604929550846201135"
PARTS = (
    "011167e12c727d4c1b0eae7123d6d829fbad02ba2fac964f9b79d2d784805a16",
    "89f7b88276599c926dc1446f6959ee06ca42e1599bafabc5b3ddb960e0fc393d",
    "1802bf1c1d9f3acb42192388d41cebc44ef2f64765c0077fa1dc89fcd3dc448a",
)
CALIBRATION = ("bj16p0", "ej16x0", "wj16p4", "wj16x0")
interval = old.interval
pack = old.pack
unpack = old.unpack


def parents(raw):
    archive = dict(raw)
    for i, pin in enumerate(PARTS):
        chunk = raw[f"parents475-{i}.z"]
        need(sha(chunk) == pin, "unverified archive")
        records = json.loads(proof.text(chunk, 2 << 20))
        for k, v in records.items():
            value = base64.b64decode(v, validate=True)
            need(archive.setdefault(k, value) == value, "changed member")
    inputs = original.integrity(archive)
    need(
        sha(archive["attest447.json"])
        == "8d4084b1ad5d4e2d1e3eae440eaa193968157ccbf4df0997cc8e9d52f4153529",
        "parent drift",
    )
    return archive, inputs


def tags(programs, probes, spec):
    for k in CALIBRATION:
        yield "arith" + k, k, 0, programs[k].code, "marker"
    for k in spec["measure"]:
        yield "edge" + k, k, 4, programs[k].code, "stress"
    for name, (desc, blob) in probes.items():
        yield "bad" + name, desc["arm"], desc["index"], blob, name
    for k in spec["measure"]:
        for i in range(4):
            yield "whole" + k + str(i), k, i, programs[k].code, None


def settings(raw):
    need(sha(raw["protocol475.md"]) == PROTOCOL, "unknown study")
    need(sha(raw["routing475.md"]) == routes.PLAN, "unknown witness protocol")
    need(sha(raw["local475.md"]) == tr.LOCAL, "private proof")
    sites = sha(raw["negative475.md"])
    need(
        sites == "89d6c605b5e54039165144273cedbabed918770eb3c2a6a74922d814eef13692",
        "unbound fault plan",
    )
    source = tr.body.sources()
    enum = source["main.cpp"].decode("ascii").split("enum SOp : H {")[1].split("}")[0]
    same([name.strip() for name in enum.split(",")], tr.OPS)
    return {
        "protocol": PROTOCOL,
        "site_plan": sites,
        "reader": {
            module.__name__: sha(Path(module.__file__).read_bytes())
            for module in (
                tr,
                tr.body,
                tr.si,
                tr.contract,
                inject,
                pre,
                continuation,
                old,
                pressure,
                original,
                tr.direct,
                tr.aliases,
                routes,
            )
        },
        "launch": sha(raw["numeric475.py"]),
        "inputs": sha(Path(__file__).read_bytes()),
        "supervisor": sha(raw["direct251.py"]),
        "syntax": sha(raw["begin419b.json"]),
        "comparison": sha(raw["result474.json"]),
        "reference": sha(raw["attest474.z"]),
        "source": {k: sha(v) for k, v in source.items()},
        "width": 16,
        "parent_proofs": list(PARTS),
        "identity": pre.IDENTITY,
        "private_access": tr.LOCAL,
        "route_protocol": routes.PLAN,
        "device": False,
        "service": False,
        "activation_checked": False,
    }


def material(raw):
    archive, inputs = parents(raw)
    grouped = {k: tr.bundle(raw, k) for k in (*gen.PARENTS, *gen.ARMS)}
    for k in gen.PARENTS:
        prog, items, _, _, info = original.bundle(archive, *inputs, k)
        need((prog, items, info) == grouped[k], "parent changed")
    owners = tr.identities(raw, grouped)
    reps = [k for k in gen.ARMS if owners[k] == k]
    descriptions = {}
    programs = {}
    for k in owners:
        p, ops, info = grouped[k]
        analysis = tr.registers(ops, p, info["registers"])
        need(analysis["unresolved_entry_reads"] == 0, "bad physical read")
        programs[k] = p
        descriptions[k] = {
            "program": p.report(),
            "record": get(raw, "asm-" + k)["step"]["stdout"],
            "code": info["code"],
            "image": info["image"],
            "step": tr.period(k),
            "owner": owners[k],
            "pressure": analysis,
            "loops": [list(q) for q in tr.loops(p)],
        }
    need(
        set(CALIBRATION) <= set(reps)
        and inject.BASE in reps
        and inject.AHEAD in reps
        and inject.BOTH in reps
        and inject.WINDOW in reps,
        "unexpected calibration collision",
    )
    return programs, descriptions, reps


def plan(raw):
    before = get(raw, "result474")
    need(
        before["values"] == 835584 * before["distinct"]
        and before["including_reuse"] == 16711680
        and before["workers"] == 18 + 4 * before["distinct"]
        and before["new_controls"] == list(continuation.SITES)
        and before["missed_negative"]["pc"] == 1125
        and len(before["negative"]) == 13
        and before["checked_partial_bytes"] == 122880
        and before["resume_receipts"] == [10, 17]
        and before["boot_receipts"] == 62
        and before["attempts_started"] == 83
        and before["boot"]["finished_after"] == 20
        and before["boot"]["repeated_results"] == 0
        and before["boot"]["complete_cost"] is False
        and not before["adopt"]
        and not before["device"],
        "PTX incomplete",
    )
    ref = pre.reference(raw)
    panel, answer = tr.contract.marker(16)
    programs, descriptions, reps = material(raw)
    negatives = list(inject.probes(programs))
    probes = {name: (spec, blob) for name, spec, blob in negatives}
    need(
        len(negatives) == len(probes) == 24
        and len({sha(blob) for _, blob in probes.values()}) == 24,
        "repeated probe",
    )
    order = [s[0] for s in tags(programs, probes, {"measure": reps})]
    need(
        len(order) == len(set(order)) == 28 + 5 * len(reps)
        and all(tag.isalnum() and len(tag) <= 32 for tag in order),
        "wrong schedule",
    )
    cases = tr.contract.descriptors(16)
    design = {
        **settings(raw),
        "order": order,
        "measure": reps,
        "inputs_by_arm": descriptions,
        "spec": ref,
        "mutations": {name: spec for name, (spec, _) in probes.items()},
        "marker": list(CALIBRATION),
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
    old = tr.ancestor(arm)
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
                b"window-count",
                b"window-entry",
                b"window-depth",
                b"lane-witness",
                b"variable-route",
                b"route-count",
                b"private-push",
                b"private-pop",
                b"fill-underflow",
                b"window-shape",
                b"incomplete-window",
                b"missing-window",
            )
        ),
        "missing host obligations",
    )
    return sha(assembly)


def compiler(raw, docs, ledger, anchor):
    stages = docs["compile"]
    build = docs["built"]
    asm = proof.prior.prior._bound(raw["assembly475.z"])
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
        elapsed = ledger.accept(job["worker"], "check475cc" + str(i), argv)
        old = interval(job, old, elapsed)
    need(proof.index(build["end"]) and build["end"] > old, "uncommitted build")
    return build["end"]
