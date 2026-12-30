"""Independent static filter for the complete coefficient transport study.

The gate reports lead candidates for isolated replay only. The serving
Watcher does not consume any of these results.
"""

import re
from collections import Counter

from ironmule import warp_replay

from . import dream_lanes495_cuda as g
from . import dream_lanes497_elf as elf
from .dream_match import need

COMMIT = "LDGDEPBAR"
COPY = "LDGSTS.E.BYPASS.128"
FENCE = "BAR.SYNC.DEFER_BLOCKING"
DOT = "IMMA.16832.S8.S8"
WIDEN = "HADD2.F32"
SHUFFLE = "SHFL.IDX"
CF = {"BRA", "BSSY", "BSYNC", "CALL.REL.NOINC", "EXIT", "BPT.TRAP"}


def regions(code):
    result = []
    for j, (pred, op, args) in enumerate(code):
        if op != "BRA":
            continue
        need(
            len(args) in (1, 2) and re.fullmatch("0x[0-9a-f]+", args[-1]),
            "unknown branch",
        )
        ptr = int(args[-1], 16)
        need(ptr % 16 == 0 and 0 <= ptr // 16 < len(code), "invalid target")
        if ptr // 16 < j:
            need(
                not pred
                and len(args) == 1
                and (not result or result[-1][1] < ptr // 16),
                "loop crossover",
            )
            result.append((ptr // 16, j))
    return result


def instructions(program, body):
    """Check selected channel, PTX width semantics and group broadcasts."""
    expected = program.forecast()
    immediates = []
    registers = []
    widths = 0
    for pred, op, args in body:
        if op == WIDEN:
            need(
                not pred
                and len(args) == 3
                and args[1] == "-RZ"
                and args[2].endswith((".H1_H1", ".H0_H0")),
                "noncanonical half expansion",
            )
            widths += 1
        if op != SHUFFLE:
            continue
        need(not pred and len(args) == 5 and args[0] == "PT", "predicated shuffle")
        if program.segmented:
            need(
                args[4] == "0x1c1f" and args[3] in ("RZ", "0x1", "0x2", "0x3"),
                "wrong supplier",
            )
            immediates.append(0 if args[3] == "RZ" else int(args[3], 16))
        else:
            need(
                args[4] == "0x1f" and re.fullmatch(r"R[0-9]+", args[3]),
                "wrong scale path",
            )
            registers.append(args[3])
    actual = len(registers) + len(immediates)
    lane_ok = (
        all(immediates.count(j) * 4 == actual for j in range(4))
        if program.segmented
        else True
    )
    sig = {
        "immediate": sorted(immediates),
        "index_registers": len(set(registers)),
        "shuffles": actual,
        "conversions": widths,
    }
    miss = []
    if not lane_ok:
        miss.append("lane")
    if len(set(registers)) != expected["index_registers"]:
        miss.append("register_index")
    if actual != 2 * expected["x_word_shuffles"]:
        miss.append("words")
    if widths != 2 * expected["expected_half_conversions"]:
        miss.append("halves")
    return sig, miss


def inspect(program, meta, decoded):
    need(
        meta["section"] == elf.section(program) and len(decoded) * 16 == meta["bytes"],
        "wrong selected symbol",
    )
    boundaries = regions(decoded)
    need(len(boundaries) == 1 + program.paired, "unresolved K sections")
    loops = {}
    for i, (start, end) in enumerate(boundaries):
        label = "pair" if i == 0 and program.paired else "single"
        body = decoded[start : end + 1]
        tally = Counter(op for _, op, _ in body)
        signature, miss = instructions(program, body)
        contract = {
            DOT: 16,
            FENCE: 4,
            COMMIT: 2,
            "DEPBAR.LE": 2,
            "LDG.E.128": 2,
            "LDSM.16.M88.4": 16,
            COPY: 8 if label == "pair" else 10,
            "HMUL2": 10,
            "FFMA.FTZ": 128,
            "I2FP.F32.S32": 64,
            "BRA": 1,
            "CALL.REL.NOINC": 1,
        }
        need(
            all(tally[name] == n for name, n in contract.items())
            and sum(tally[op] for op in CF) == 2
            and body[-2] == ("@P0", "CALL.REL.NOINC", [hex((end + 1) * 16)])
            and body[-1] == ("", "BRA", [hex(start * 16)]),
            "changed operation, barrier or control flow",
        )
        loops[label] = {
            "start": start,
            "end": end,
            "sites": len(body),
            "counts": dict(tally),
            "delivery": signature,
            "miss": miss,
        }
    all_ops = Counter(x[1] for x in decoded)
    need(
        sum(loop["sites"] for loop in loops.values()) <= len(decoded)
        and all_ops[SHUFFLE] == sum(q["delivery"]["shuffles"] for q in loops.values()),
        "unaccounted work",
    )
    return {
        "code": meta["code"],
        "registers": meta["registers"],
        "sites": len(decoded),
        "frame": meta["frame"],
        "stack": meta["stack"],
        "loops": loops,
        "all_ops": dict(all_ops),
    }


def evaluate(program, trial, ref):
    reasons = set()
    a = ref["all_ops"]
    b = trial["all_ops"]
    if trial["frame"] or trial["stack"] or any(k.startswith(("LDL", "STL")) for k in b):
        reasons.add("stack")
    if trial["registers"] > ref["registers"]:
        reasons.add("pressure")
    if trial["sites"] > ref["sites"]:
        reasons.add("extent")
    if set(b) - set(a):
        reasons.add("opcode")
    if any(b.get(k, 0) > a.get(k, 0) for k in CF):
        reasons.add("control")
    if any(
        a.get(k, 0) != b.get(k, 0)
        for k in a.keys() | b.keys()
        if k.startswith(
            ("LD", "ST", "BAR", "DEP", "IMMA", "FFMA", "HMUL", "FMUL", "BPT")
        )
    ):
        reasons.add("invariant")
    baseline = []
    after = []
    expected = program.forecast()
    changes = {}
    need(set(trial["loops"]) == set(ref["loops"]), "incomplete dispatch")
    for route in ("single", "pair"):
        if route not in ref["loops"]:
            continue
        old = ref["loops"][route]
        new = trial["loops"][route]
        before = old["sites"]
        actual = new["sites"]
        baseline.append(before)
        after.append(actual)
        if actual >= before:
            reasons.add(route + "_loop")
        if any(m in ("lane", "words", "halves") for m in new["miss"]):
            reasons.add(route + "_delivery")
        diff = {
            k: new["counts"].get(k, 0) - old["counts"].get(k, 0)
            for k in sorted(set(old["counts"]) | set(new["counts"]))
        }
        error = actual - before - 2 * expected["estimated_issue_change"]
        need(sum(diff.values()) == actual - before, "missing K sites")
        changes[route] = {
            "sites": actual - before,
            "miss": new["miss"],
            "sites_error": error,
            "counts": {k: v for k, v in diff.items() if v},
        }
    result = warp_replay.Result(
        program,
        trial["code"],
        tuple(baseline),
        tuple(after),
        trial["sites"],
        trial["registers"],
        tuple(sorted(reasons)),
    )
    return result, changes


def panel(entries):
    corpus = g.channels.corpus()
    need(
        set(entries) == set(corpus)
        and len({r["code"] for r in entries.values()}) == 64,
        "incomplete or aliased panel",
    )
    need(
        entries["sw0"]["code"] == g.PARENT_CODE
        and entries["pw0"]["code"] == g.PAIRED_CODE,
        "different controls",
    )
    labels = []
    cases = {}
    misses = Counter()
    for arm, program in corpus.items():
        trial = entries[arm]
        ref = entries[g.CONTROLS[int(program.paired)]]
        if arm in g.CONTROLS:
            need(
                not trial["stack"]
                and not trial["frame"]
                and not any(r["miss"] for r in trial["loops"].values()),
                "invalid control",
            )
            continue
        row, changes = evaluate(program, trial, ref)
        labels.append(row)
        misses.update(row.veto)
        cases[arm] = {
            "registers": row.registers,
            "extent": row.extent,
            "deltas": changes,
            "reasons": list(row.veto),
            "benefit": row.benefit,
            "advisory_only": True,
        }
    by = {}
    for flag in (False, True):
        passed = sorted(
            (r for r in labels if r.program.paired == flag and not r.veto),
            key=lambda r: r.rank,
        )
        by[g.CONTROLS[int(flag)]] = {
            "eligible": [r.program.key for r in passed],
            "select": passed[0].program.key if passed else None,
        }
    return {
        "details": cases,
        "shortlist": by,
        "vetoes": dict(misses),
        "device": False,
        "grant": False,
    }, labels
