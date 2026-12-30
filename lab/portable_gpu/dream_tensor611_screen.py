"""Necessary conditions for a three-path tensor experiment.

Original single and paired reductions retain every prior constraint.
The new reduction must meet the single-path delivery distance as well.
Name resolution, the explicit source mapping and every dynamic path
still require proof outside this preflight. There is no service grant.
"""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_sparse605_structure as control
from .dream_match import need

order = control.order
test = control.masks
demo = control.control
BASE = {"pair": (673, 24), "single": (673, 25), "fold": (672, 25)}
STAT = {
    test.HIGH: 8,
    test.LOW: 8,
    "LDG.E.128": 2,
    demo.FENCE: 4,
    demo.COMMIT: 2,
    "DEPBAR.LE": 2,
    "LDSM.16.M88.4": 16,
    "I2F.F16": 16,
    "HMUL2": 10,
    "SHFL.IDX": 48,
    "CALL.REL.NOINC": 1,
    "BRA": 1,
}


def _block(code, bounds, baseline):
    a, b = bounds
    body = code[a : b + 1]
    ops = Counter(q[1] for q in body)
    copies = ops[demo.COPY]
    fused = ops["FFMA.FTZ"]
    name = {(8, 128): "pair", (10, 128): "single", (10, 64): "fold"}.get(
        (copies, fused)
    )
    need(name is not None, "unknown projection")
    original = "single" if name == "fold" else name
    prices = baseline["loops"][original]["counts"]
    target = STAT | {
        "I2FP.F32.S32": fused // 2,
        "FMUL.FTZ": fused // 2 + 10,
        "HADD2.F32": 40 + fused // 2,
    }
    problems = set()
    if any(ops[k] != n for k, n in target.items()):
        problems.add("inventory")
    if name != "fold" and any(
        ops[k] != prices.get(k, 0)
        for k in set(prices) | set(ops)
        if k.startswith(control.PRESERVE)
    ):
        problems.add("changed")
    if name == "fold" and any(
        ops[k] > prices.get(k, 0) for k in ops if k.startswith(("LD", "ST"))
    ):
        problems.add("memory")
    if sum(ops[k] for k in demo.CF) != 2 or body[-2:] != [
        ("@P0", "CALL.REL.NOINC", [hex((b + 1) * 16)]),
        ("", "BRA", [hex(a * 16)]),
    ]:
        problems.add("edge")
    deliveries = []
    adjustment = []
    for i, ins in enumerate(body):
        guard, op, terms = ins
        if op.startswith("IMMA"):
            test.dot(ins)
        if op == test.MUL and len(terms) == 3 and terms[2] == "0.0625" and not guard:
            adjustment.append(i)
        if op == demo.WIDEN and (
            guard
            or len(terms) != 3
            or terms[1] != "-RZ"
            or not terms[2].endswith((".H1_H1", ".H0_H0"))
        ):
            problems.add("extension")
        if op == demo.SHUFFLE:
            if guard or len(terms) != 5 or terms[0] != "PT" or terms[4] != "0x1c1f":
                problems.add("exchange")
            else:
                deliveries.append(terms[3])
    if len(adjustment) != 10:
        problems.add("scale")
    if Counter(deliveries) != Counter({"RZ": 12, "0x1": 12, "0x2": 12, "0x3": 12}):
        problems.add("supply")
    sites, distance = BASE[name]
    if len(body) > sites:
        problems.add("sites")
    try:
        timing = order.schedule(body, original)
    except ValueError:
        timing = None
        problems.add("pipeline")
    else:
        if timing["lead"] < distance or timing["late"]:
            problems.add("lead")
    return name, {
        "start": a,
        "end": b,
        "sites": len(body),
        "counts": dict(ops),
        "timing": timing,
        "refusals": sorted(problems),
        "body": sha(encode(body)),
        "adjustment": adjustment,
    }


def screen(meta, code, ptx, baseline):
    need(
        type(code) is list
        and type(ptx) is bytes
        and meta["entry"] == sha(ptx)
        and meta["parameters"] == 9
        and meta["extent"] == 60
        and meta["bytes"] == 16 * len(code)
        and all(ptx.count(k.encode()) == 24 for k in test.DOTWORDS)
        and ptx.count(b"mma.sync.") == 48,
        "unexpected ABI or PTX",
    )
    need(
        {
            k: (baseline["loops"][k]["sites"], baseline["loops"][k]["timing"]["lead"])
            for k in ("pair", "single")
        }
        == control.LIMITS,
        "wrong control",
    )
    found = {}
    limits = []
    last = -1
    for a, b in control.regions(code):
        need(a > last, "overlapping branches")
        name, desc = _block(code, (a, b), baseline)
        need(name not in found, "duplicate path")
        found[name] = desc
        limits.extend(name + "_" + v for v in desc["refusals"])
        last = b
    need(set(found) == set(BASE), "missing path")
    all_ops = Counter(x[1] for x in code)
    extra = sorted(set(all_ops) - set(baseline["opcodes"]))
    if extra:
        limits.append("opcode")
    if (
        meta["frame"]
        or meta["stack"]
        or any(k.startswith(("STL", "LDL")) for k in all_ops)
    ):
        limits.append("stack")
    if meta["registers"] > control.REGISTER_LIMIT:
        limits.append("registers")
    if not meta["flat_unit"] or meta["children"]:
        limits.append("helper")
    if (all_ops[test.HIGH], all_ops[test.LOW], all_ops[demo.SHUFFLE]) != (24, 24, 144):
        limits.append("operations")
    return {
        "code": meta["code"],
        "registers": meta["registers"],
        "all_ops": dict(all_ops),
        "resource_vetoes": sorted(set(limits)),
        "inherited": found,
        "unreviewed": extra,
        "physical_words": sha(encode(code)),
        "fully_checked": False,
        "service": False,
        "eligible": False,
        "preflight": not limits,
    }
