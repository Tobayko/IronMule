"""Strict structural screen for research replay. No serving authorization."""

import re
from collections import Counter

from ironmule.expert_transfer import Label

from . import dream_lanes497_gate as screen
from . import dream_lanes502_gate as order
from . import dream_nibble517_image as image
from .dream_match import need

HIGH = "IMMA.16832.U8.S8"
LOW = screen.DOT
MUL = "FMUL.FTZ"
BASES = {"single": (696, 24), "pair": (706, 20)}
CONTROL = ("sgc", "ec")
TYPES = {"single": (2, 10), "pair": (2, 8)}
DOTWORDS = (
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32",
    "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32",
)


def corrections(a):
    mask = a.program.mask & 10 if a.correction == "x" else 0
    return 16 - 6 * mask.bit_count()


def dot(group):
    pred, kind, operands = group
    need(
        not pred and kind in (HIGH, LOW) and len(operands) == 4 and operands[3] == "RZ",
        "unknown dot contract",
    )
    for value, scope, n in zip(
        operands[:3], ("", ".ROW", ".COL"), (4, 4, 2), strict=True
    ):
        match = re.fullmatch(r"R([0-9]+)" + re.escape(scope), value)
        need(
            match and 0 <= int(match[1]) <= 256 - n and int(match[1]) % n == 0,
            "dot alignment or orientation",
        )


def inspect(a, meta, decoded, ptx):
    p = a.program
    need(
        meta["section"] == image.section(a)
        and meta["unit"] == a.key
        and len(decoded) * 16 == meta["bytes"]
        and image.sha(ptx) == meta["entry"],
        "wrong selected symbol",
    )
    boundaries = screen.regions(decoded)
    need(len(boundaries) == 1 + int(p.paired), "unresolved reduction")
    types = [ptx.count(word.encode()) for word in DOTWORDS]
    need(
        types == [8 * len(boundaries)] * 2 and ptx.count(b"mma.sync.") == sum(types),
        "different PTX arithmetic",
    )
    loops = {}
    for i, (start, end) in enumerate(boundaries):
        label = "pair" if i == 0 and p.paired else "single"
        body = decoded[start : end + 1]
        tally = Counter(op for _, op, _ in body)
        delivery, miss = screen.instructions(p, body)
        contract = {
            HIGH: 8,
            LOW: 8,
            screen.FENCE: 4,
            screen.COMMIT: 2,
            "DEPBAR.LE": 2,
            "LDG.E.128": 2,
            "LDSM.16.M88.4": 16,
            screen.COPY: TYPES[label][1],
            "HMUL2": 10,
            "FFMA.FTZ": 128,
            "I2FP.F32.S32": 64,
            "BRA": 1,
            "CALL.REL.NOINC": 1,
        }
        need(
            all(tally[name] == n for name, n in contract.items())
            and sum(tally[op] for op in screen.CF) == 2
            and body[-2] == ("@P0", "CALL.REL.NOINC", [hex((end + 1) * 16)])
            and body[-1] == ("", "BRA", [hex(start * 16)]),
            "changed operation, barrier or control flow",
        )
        adjustments = []
        for j, (pred, kind, args) in enumerate(body):
            if kind.startswith("IMMA"):
                dot((pred, kind, args))
            if kind == MUL and len(args) == 3 and args[2] == "0.0625" and not pred:
                adjustments.append(j)
        if tally[MUL] != 64 + corrections(a) or len(adjustments) != corrections(a):
            miss.append("inverse")
        loops[label] = {
            "start": start,
            "end": end,
            "sites": len(body),
            "counts": dict(tally),
            "delivery": delivery,
            "miss": miss,
            "scales": adjustments,
        }
    all_ops = Counter(x[1] for x in decoded)
    need(
        sum(loop["sites"] for loop in loops.values()) <= len(decoded)
        and all_ops[screen.SHUFFLE]
        == sum(q["delivery"]["shuffles"] for q in loops.values())
        and all_ops[HIGH] == all_ops[LOW] == 8 * len(loops),
        "unaccounted work",
    )
    entry = {
        "code": meta["code"],
        "registers": meta["registers"],
        "sites": len(decoded),
        "frame": meta["frame"],
        "stack": meta["stack"],
        "loops": loops,
        "all_ops": dict(all_ops),
    }
    return {"body": entry, "schedule": order.audit(decoded, entry), "types": types}


def classify(a, trial, ref):
    p = a.program
    after = trial["body"]
    before = ref["body"]
    require = ("single", "pair")[: 1 + int(p.paired)]
    need(
        set(after["loops"])
        == set(before["loops"])
        == set(trial["schedule"])
        == set(ref["schedule"])
        == set(require)
        and before["registers"] == (122 if p.paired else 121)
        and not before["stack"]
        and not before["frame"],
        "incomplete reference",
    )
    reasons = set()
    old = before["all_ops"]
    new = after["all_ops"]
    pressure = after["registers"] - before["registers"]
    if (
        after["frame"]
        or after["stack"]
        or any(k.startswith(("LDL", "STL")) for k in new)
    ):
        reasons.add("stack")
    if pressure > 0:
        reasons.add("pressure")
    if after["sites"] > before["sites"]:
        reasons.add("extent")
    if set(new) - set(old) - {HIGH}:
        reasons.add("opcode")
    if any(old.get(k, 0) != new.get(k, 0) for k in screen.CF):
        reasons.add("control")
    expected = Counter(old)
    expected[LOW] -= 8 * len(require)
    expected[HIGH] += 8 * len(require)
    expected[MUL] += corrections(a) * len(require)
    immutable = (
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
    )
    if any(
        new.get(k, 0) != expected[k]
        for k in set(new) | set(expected)
        if k.startswith(immutable)
    ):
        reasons.add("invariant")
    savings = []
    margins = []
    for key in require:
        prior = before["loops"][key]
        current = after["loops"][key]
        schedule = trial["schedule"][key]
        need(
            (prior["sites"], ref["schedule"][key]["lead"]) == BASES[key]
            and not ref["schedule"][key]["late"]
            and prior["counts"][LOW] == 16
            and prior["counts"][MUL] == 64,
            "wrong local predecessor",
        )
        savings.append(prior["sites"] - current["sites"])
        margins.append(schedule["lead"] - BASES[key][1])
        if savings[-1] <= 0:
            reasons.add("loop_" + key)
        if schedule["late"]:
            reasons.add("late_" + key)
        if margins[-1] < 0:
            reasons.add("lead_" + key)
        for issue in current["miss"]:
            reasons.add(issue + "_" + key)
        physical = current["counts"]
        if any(
            physical.get(k, 0) != prior["counts"].get(k, 0)
            for k in set(physical) | set(prior["counts"])
            if k.startswith(immutable) and k not in (LOW, HIGH, MUL)
        ):
            reasons.add("invariant_" + key)
    return Label(
        a,
        after["code"],
        tuple(savings),
        pressure,
        tuple(margins),
        tuple(sorted(reasons)),
    )


def choose(labels):
    """Select separately in each dispatch. Failures never become fallbacks."""
    need(
        len(labels) == 128 and len({r.action for r in labels}) == 128,
        "partial outcomes",
    )
    selected = {}
    for kind in (False, True):
        passed = sorted(
            (r for r in labels if r.action.program.paired == kind and not r.veto),
            key=lambda q: (q.rank[:-1], -min(q.lead), q.action.key),
        )
        selected[CONTROL[int(kind)]] = {
            "eligible": [r.action.key for r in passed],
            "winner": passed[0].action.key if passed else None,
        }
    return selected
