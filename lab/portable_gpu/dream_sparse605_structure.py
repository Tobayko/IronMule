"""Veto unsafe changes in inherited reduction loops, even before evaluation.

This is a necessary screen only. It also reports new or unresolved opcodes.
Only assembled execution with the full instruction and numerical audits
could answer the remaining questions. Nothing here opens a service path.
"""

import re
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_lanes502_gate as order
from . import dream_nibble517_gate as masks
from .dream_match import need

ORIGINAL = "5d0db4c55f0f8b801b0004e9f10d5cc53d8962ba27862786ae9d95c7a90e9263"
REGISTER_LIMIT = 118
LIMITS = {"single": (673, 25), "pair": (673, 24)}
PRESERVE = (
    "LD",
    "ST",
    "BAR",
    "DEP",
    "IMMA",
    "FF",
    "HM",
    "FM",
    "I2",
    "MUFU",
    "BPT",
    "FADD",
    "HADD",
    "SHFL",
)
control = order.screen
HEX = re.compile(r"0x[0-9a-f]+")


def regions(code):
    """Retain the actual back edge even for a newly predicated loop."""
    need(type(code) is list and 0 < len(code) <= 4096, "unexpected instruction extent")
    groups = []
    for i, (_, op, words) in enumerate(code):
        if op != "BRA":
            continue
        need(len(words) in (1, 2) and HEX.fullmatch(words[-1]), "unknown branch")
        ptr = int(words[-1], 16)
        need(ptr % 16 == 0 and 0 <= ptr // 16 < len(code), "unbound jump")
        if ptr // 16 < i:
            groups.append((ptr // 16, i))
    return groups


def _read(rows, a, b):
    body = rows[a : b + 1]
    ops = Counter(r[1] for r in body)
    label = {8: "pair", 10: "single"}.get(ops[control.COPY])
    is_tensor = any(k.startswith("IMMA") for k in ops)
    # Determine the kind by the inherited physical copy count, not the
    # position at which the compiler happened to place it.
    if not is_tensor or label is None:
        return None, {"start": a, "end": b, "sites": len(body), "counts": dict(ops)}
    valid = body[-2:] == [
        ("@P0", "CALL.REL.NOINC", [hex((b + 1) * 16)]),
        ("", "BRA", [hex(a * 16)]),
    ]
    checks = []
    if not valid or sum(ops[k] for k in control.CF) != 2:
        checks.append("edge")
    for ins in body:
        if ins[1].startswith("IMMA"):
            try:
                masks.dot(ins)
            except ValueError:
                checks.append("dot")
    if ops[masks.HIGH] != 8 or ops[masks.LOW] != 8 or ops["FFMA.FTZ"] != 128:
        checks.append("arithmetic")
    if (
        sum(
            1
            for pred, op, x in body
            if not pred and op == masks.MUL and len(x) == 3 and x[2] == "0.0625"
        )
        != 10
    ):
        checks.append("adjustment")
    slots, distance = LIMITS[label]
    if len(body) > slots:
        checks.append("sites")
    try:
        schedule = order.schedule(body, label)
    except ValueError:
        schedule = None
        checks.append("pipeline")
    if schedule is not None and (schedule["lead"] < distance or schedule["late"]):
        checks.append("lead")
    return label, {
        "start": a,
        "end": b,
        "sites": len(body),
        "counts": dict(ops),
        "timing": schedule,
        "refusals": sorted(set(checks)),
        "body": sha(encode(body)),
    }


def scan(rows):
    hits = {}
    extra = []
    guards = []
    last = -1
    for a, b in regions(rows):
        if a <= last:
            guards.append("overlap")
        last = b
        label, data = _read(rows, a, b)
        if label is not None and label not in hits:
            hits[label] = data
        else:
            extra.append(data)
    if set(hits) != set(LIMITS):
        guards.append("unresolved")
    return hits, extra, guards


def reference(meta, rows):
    hits, extra, guards = scan(rows)
    need(
        meta["code"] == ORIGINAL
        and meta["registers"] == REGISTER_LIMIT
        and meta["frame"] == meta["stack"] == 0
        and len(rows) == 2040
        and not guards
        and not extra,
        "different control",
    )
    for key, v in hits.items():
        need(
            not v["refusals"]
            and (v["sites"], v["timing"]["lead"]) == LIMITS[key]
            and v["counts"]["HADD2.F32"] == 104
            and v["counts"]["SHFL.IDX"] == 48,
            "different inherited arithmetic",
        )
    return {
        "loops": hits,
        "opcodes": sorted({op for _, op, _ in rows}),
        "stream": sha(encode(rows)),
    }


def inspect(meta, rows, baseline):
    need(
        meta["parameters"] == 9
        and meta["extent"] == 60
        and meta["bytes"] == 16 * len(rows),
        "different parameters",
    )
    inherited, new, problems = scan(rows)
    all_ops = Counter(x[1] for x in rows)
    if (
        meta["frame"]
        or meta["stack"]
        or any(k.startswith(("STL", "LDL")) for k in all_ops)
    ):
        problems.append("stack")
    if meta["registers"] > REGISTER_LIMIT:
        problems.append("registers")
    if all_ops[masks.HIGH] != 16 or all_ops[masks.LOW] != 16:
        problems.append("tensor_inventory")
    if len(new) != 1:
        problems.append("unknown_path")
    for kind, body in inherited.items():
        old = baseline["loops"][kind]["counts"]
        actual = body["counts"]
        if any(
            old.get(k, 0) != actual.get(k, 0)
            for k in set(old) | set(actual)
            if k.startswith(PRESERVE)
        ):
            problems.append(kind + "_changed")
        if set(actual) - set(baseline["opcodes"]):
            problems.append(kind + "_opcode")
        problems.extend(kind + "_" + failure for failure in body["refusals"])
    return {
        "code": meta["code"],
        "registers": meta["registers"],
        "all_ops": dict(all_ops),
        "resource_vetoes": sorted(set(problems)),
        "inherited": inherited,
        "other_loops": new,
        "unreviewed": sorted(set(all_ops) - set(baseline["opcodes"])),
        "fully_checked": False,
        "service": False,
        "eligible": False,
    }
