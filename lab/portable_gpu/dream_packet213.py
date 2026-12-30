"""One fixed isolated GGML diagnostic. No production dispatch or inference."""

import json
from collections import Counter
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_origin212_memory as previous
from . import dream_stream169 as old
from .dream_match import need

SEED = 213173
STAGES = {
    "check": (0, 0),
    "fit": (0, 0),
    "left": (0, 1),
    "right": (1, 0),
    "blind": (1, 1),
}
BODY = "274b390b4762ce86db96f308c1ec5cb10b73223ef80f123c0d900e4169de5024"


def source():
    prefix = Path(old.__file__).with_suffix(".cpp").read_bytes()
    body = Path(__file__).with_suffix(".cpp").read_bytes()
    need(sha(prefix) == old.SOURCE and sha(body) == BODY, "foreign source")
    text = prefix.decode()
    head = text[: text.index("void run(")]
    head = head.replace("gen.next(31)-15", "gen.next(17)-8").replace(
        "bounded by 15", "bounded by 8"
    )
    main = text[text.index("int main()") : text.index("    int seed,n,distinct;")]
    tail = text[text.index("    require(feof(f)") :]
    return (
        head.encode()
        + body
        + main.encode()
        + b"""
    Fixture fixture(213173);
    int id,n,slot;
    char arms[32];
    while(fscanf(f,"%d%d%d%31s",&id,&n,&slot,arms)==4)
        run(fixture,id,n,slot,arms,cores,f);
"""
        + tail.encode()
    )


def triples(case):
    for treatment in "BP" if case % 2 == 0 else "PB":
        for j in range(2):
            order = (case // 2 + j + int(treatment == "P")) % 2
            seq = treatment + "AA" if order else "A" + treatment + "A"
            yield treatment, order, seq


def cases(data, proof, stage):
    need(stage in STAGES, "unregistered phase")
    for value, name in ((data, "ranks201.bin"), (proof, "source201.json")):
        need(
            type(value) is bytes and sha(value) == previous.INPUTS[name],
            "foreign archive",
        )
    rows = previous.receipt.unpack(data, json.loads(proof))
    i, j = STAGES[stage]
    for m, (mode, (n, _)) in enumerate(previous.receipt.SHAPES.items()):
        for layer in range(1 if stage == "check" else 3):
            for slot in (
                (1,)
                if stage == "check"
                else ((m + layer + i) % 2, 1 - (m + layer + i) % 2)
            ):
                pick = rows[mode, i, j, slot][layer]
                half = n * 4
                need(
                    pick[half:] + pick[:half] == rows[mode, i, j, 1 - slot][layer],
                    "changed slot order",
                )
                case = (((2 * i + j) * 3 + m) * 3 + layer) * 2 + slot
                seq = (
                    "ABP"
                    if stage == "check"
                    else "".join(x * 2 for _, _, s in triples(case) for x in s)
                )
                yield case, n, slot, seq, pick


def schedule(data, proof, stage):
    return "".join(
        f"{case} {n} {slot} {seq} " + " ".join(map(str, picks)) + "\n"
        for case, n, slot, seq, picks in cases(data, proof, stage)
    ).encode()


def exposure(data, proof):
    rows = []
    for stage in list(STAGES)[1:]:
        for case, n, slot, _, picks in cases(data, proof, stage):
            left = Counter(picks[: 4 * n])
            right = Counter(picks[4 * n :])
            freq = left + right
            groups = sum(k // 4 for k in freq.values())
            tails = sum(k % 4 for k in freq.values())
            flips = sum(left[e] * right[e] for e in freq)
            visits = [i for e in sorted(freq) for i, v in enumerate(picks) if v == e]
            # Count changed pairs independently from stable compacted positions.
            positions = sorted(
                range(len(picks)), key=lambda i: (picks[i], (i + 4 * n) % (8 * n))
            )
            actual = 0
            offset = 0
            for e in sorted(freq):
                chunk = positions[offset : offset + freq[e]]
                actual += sum(
                    a > b for k, a in enumerate(chunk) for b in chunk[k + 1 :]
                )
                offset += freq[e]
            need(
                actual == flips and len(visits) == 4 * groups + tails == 8 * n,
                "work mismatch",
            )
            rows.append(
                {
                    "case": case,
                    "slot": slot,
                    "n": n,
                    "packets": groups,
                    "tails": tails,
                    "reversals": flips,
                    "ranks": sha(picks),
                }
            )
    return rows
