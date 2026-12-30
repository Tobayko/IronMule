"""Check the per-step asynchronous pipeline before selecting a reader.

A count of the right operations cannot establish the load/wait order.
Distances are instruction offsets. They are never used as cycle counts.
"""

import re
from collections import Counter
from dataclasses import replace

from . import dream_lanes497_gate as screen
from .dream_match import need

H = "LDG.E.128"
C = screen.COMMIT
W = "DEPBAR.LE"
B = screen.FENCE
X = screen.COPY
NAMES = {H: "H", C: "C", W: "W", B: "B"}
ARITH = (
    "FFMA.",
    "FMUL.",
    "IADD",
    "I2",
    "HADD",
    "HMUL",
    "LOP",
    "IMAD",
    "PRMT",
    "SHF.",
    "LEA",
    "IMMA.",
)
INDEX = re.compile(r"\bR([0-9]+)\b")


def usage(stream, head):
    """First explicit reference to any of the four returned registers.

    Restrict this diagnostic to the known, scalar first consumer. Refuse
    to infer an independent site across control transfer or register reuse.
    """
    guard, op, args = stream[head]
    need(
        not guard and op == H and len(args) == 2 and INDEX.fullmatch(args[0]),
        "unrecognized weight load",
    )
    start = int(args[0][1:])
    need(start % 4 == 0 and 0 <= start <= 248, "unaligned read")
    bank = set(range(start, start + 4))
    plain = 0
    for i in range(head + 1, len(stream)):
        pred, kind, words = stream[i]
        need(kind not in screen.CF, "unresolved first use")
        touched = {int(r) for r in INDEX.findall(" ".join(words))}
        if bank & touched:
            need(
                kind.startswith(
                    ("SHF.", "LOP", "PRMT", "IMAD", "HMUL", "IADD", "HADD", "I2", "MOV")
                )
                and not ({int(r) for r in INDEX.findall(words[0])} & bank)
                - {int(r) for r in INDEX.findall(" ".join(words[1:]))},
                "unknown first consumer",
            )
            return {"span": i - head, "consumer": kind, "independent_arithmetic": plain}
        if not pred and kind.startswith(ARITH):
            plain += 1
    raise ValueError("unreferenced weight")


def schedule(body, kind):
    need(kind in ("single", "pair"), "unknown reduction region")
    events = []
    access = {code: [] for code in (*NAMES, X)}
    for i, (pred, op, args) in enumerate(body):
        if op in access:
            access[op].append(i)
        if op in NAMES:
            need(
                not pred
                and (op == H or args == {W: ["SB0", "0x0"], B: ["0x0"], C: [""]}[op]),
                "pipeline operand",
            )
            events.append(NAMES[op])
    signature = "".join(events)
    need(
        re.fullmatch(r"(?:(?:HCW|CHW|CWH)BB){2}", signature), "different barrier order"
    )
    copies = 4 if kind == "pair" else 5
    need(
        len(access[X]) == copies * 2
        and all(
            (access[B][1] if n else -1) < ix < access[C][n]
            for j, ix in enumerate(access[X])
            for n in [j // copies]
        ),
        "copy outside stage",
    )
    steps = [
        dict(header=h, wait=w, delta=w - h, commit=c, **usage(body, h))
        for h, c, w in zip(access[H], access[C], access[W], strict=True)
    ]
    return {
        "order": signature,
        "steps": steps,
        "late": sum(item["delta"] <= 0 for item in steps),
        "lead": min(item["delta"] for item in steps),
    }


def audit(rows, detail):
    regions = screen.regions(rows)
    slots = detail["loops"]
    need(
        len(regions) == len(slots) and set(slots) in ({"single"}, {"single", "pair"}),
        "incomplete schedule",
    )
    checked = {}
    for i, (a, b) in enumerate(regions):
        label = "pair" if i == 0 and len(regions) > 1 else "single"
        meta = slots[label]
        need(
            (meta["start"], meta["end"], meta["sites"]) == (a, b, b - a + 1),
            "unknown boundary",
        )
        checked[label] = schedule(rows[a : b + 1], label)
    return checked


def refine(labels, timing):
    need(set(timing) == set(screen.g.channels.corpus()), "partial order census")
    trials = []
    for arm in screen.g.CONTROLS:
        need(all(not v["late"] for v in timing[arm].values()), "invalid predecessor")
    for record in labels:
        reasons = set(record.veto)
        for k, r in timing[record.program.key].items():
            if r["late"]:
                reasons.add("late_" + k)
        trials.append(replace(record, veto=tuple(sorted(reasons))))
    return trials


def choose(labels, timing):
    """Search the two regions independently. Never transfer an approval."""
    targets = {}
    for k, parent in (("single", "sw0"), ("pair", "pw0")):
        prior = timing[parent][k]["lead"]
        pool = [v for v in labels if v.program.paired == (k == "pair") and not v.veto]

        def rank(v, slot=k, floor=prior):
            return (
                not v.program.segmented,
                timing[v.program.key][slot]["lead"] < floor,
                v.rank,
            )

        order = sorted(pool, key=rank)
        targets[k] = {
            "held": [v.program.key for v in order],
            "select": order[0].program.key if order else None,
            "prior": prior,
        }
    return targets


def effects(timing, entries):
    """Matched compiler interventions, keeping the other four factors fixed."""
    contrasts = []
    for label, program in screen.g.channels.corpus().items():
        sign = (16 if program.segmented else 0) + program.mask
        for bit in (1, 2, 4, 8, 16):
            if bit & sign:
                continue
            updated = sign | bit
            sibling = type(program)(
                program.paired, bool(updated & 16), updated & 15
            ).key
            left, right = entries[label], entries[sibling]
            slots = {}
            for k, old in timing[label].items():
                new = timing[sibling][k]
                slots[k] = {m: new[m] - old[m] for m in ("late", "lead")}
                slots[k]["saved"] = (
                    left["loops"][k]["sites"] - right["loops"][k]["sites"]
                )
            contrasts.append(
                {
                    "source": label,
                    "target": sibling,
                    "bit": bit,
                    "pressure": right["registers"] - left["registers"],
                    "changes": slots,
                }
            )
    need(
        Counter(r["bit"] for r in contrasts) == {bit: 32 for bit in (1, 2, 4, 8, 16)},
        "missing intervention",
    )
    return contrasts
