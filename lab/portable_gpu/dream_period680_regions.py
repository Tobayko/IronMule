"""Evaluate constant two-block displacements on every observed request.

Sector counts are requests summed across warp instructions and planes.
They do not measure throughput, cache hits, bandwidth, stall time or DRAM.
No data is loaded into a serving model or copied to a device.
"""

import json
from collections import Counter

import numpy as np

from ironmule import expert_block_period as period
from ironmule import expert_table
from ironmule._experience_store import encode, sha

from . import dream_holdout677_batch as batch
from . import dream_stripes655_regions as prior
from .dream_match import need
from .dream_pairs494_counters import get, same, unpack

STUDY = "23ca282a668e88d3ad5b31baa92a500e002c1cfd04dcde87f20f61615c67a09e"
SHADOW = prior.SHADOW


def spectrum(shape):
    """Expand actual row and K order, then enumerate the full warp program."""
    logical = np.arange(36864, dtype="<u4").reshape(512, 4, 2, 9)
    chunks = {
        "meta0": logical[:, :, 0, :1],
        "meta1": logical[:, :, 1, :1],
        "data0": logical[:, :, 0, 1:],
        "data1": logical[:, :, 1, 1:],
    }
    inverse = np.concatenate([chunks[k] for k in shape.order], axis=2).ravel()
    target = np.empty_like(inverse)
    target[inverse] = np.arange(36864)
    need(
        np.array_equal(inverse[target], np.arange(36864))
        and np.array_equal(target[inverse], np.arange(36864)),
        "noninvertible block",
    )
    add = np.asarray(shape.offsets, dtype=np.int64)
    deltas = np.repeat(add, [1, 8, 1, 8])
    a = (target.astype(np.int64) - np.arange(36864)).reshape(-1, 18) * 16
    need(
        np.all(a == deltas) and np.all(target // 18 == np.arange(36864) // 18),
        "nonlocal displacement",
    )
    phases = []
    for paired in (False, True):
        h, q = prior.warps(target, paired)
        series = []
        for i in range(8):
            oracle = (prior._requests(h + i, 2), prior._requests(q + i, 1))
            same(oracle, period.prices(shape, paired, i * 16))
            need(shape.allowed(16 * i) == (oracle[1][0] == 32768), "misaligned member")
            series.append(oracle)
        phases.append(series)
    return {
        "order": list(shape.order),
        "name": shape.fingerprint,
        "shift": list(shape.offsets),
        "direction": sha(target.tobytes()),
        "inverse": sha(inverse.tobytes()),
        "phases": phases,
        "movement": list(shape.score[:4]),
    }


def enumerate_all():
    table = [spectrum(a) for a in period.programs()]
    baseline = table[0]["phases"]
    held = period.choices()
    need(
        len(table) == 24
        and table[0]["name"] == period.ORIGINAL.fingerprint
        and len(held) == 12,
        "wrong search space",
    )
    for item in table:
        viable = item["name"] in {v.fingerprint for v in held}
        for i, series in enumerate(item["phases"]):
            for phase, (h, q) in enumerate(series):
                oldhead, oldq = baseline[i][phase]
                same(h, oldhead)
                if viable and phase % 2 == 0:
                    same(q, [oldq[0] - 4096, oldq[1] - 1024])
                if viable and phase % 2 == 1:
                    need(q[0] > oldq[0] and q[1] > oldq[1], "missing shift control")
    need(
        held[0].score[:3] == held[1].score[:3] == (9, 8, 16) and held[2].score[0] > 9,
        "unproven selection",
    )
    return table


def population(raw):
    need(
        sha(raw["plan680.md"]) == STUDY
        and sha(raw["decision663.json"]) == batch.SUMMARY,
        "wrong holdout",
    )
    old = get(raw, "census637")
    corpus = []
    changes = json.loads(unpack(raw["costs652.z"]))
    for label, index in (("original", 481), ("expanded", 571), ("heldout", 661)):
        maps = get(raw, f"maps{index}")
        hists = [tuple(h) for case in maps for frame in case["blocks"] for h in frame]
        if index == 661:
            fresh = batch.decode(raw["expected663.z"], batch.ORDER)
            records = [
                {
                    "identity": r["identity"],
                    "widths": r["layer"]["widths"],
                    "writer": r["writer"]["tagged"]["metrics"],
                    "after": r["totals"]["v646"],
                }
                for r in fresh
            ]
        else:
            records = old[label]["records"]
            for i, r in enumerate(records, len(corpus)):
                same(changes[i]["after"]["global_input"], r["after"]["global_input"])
        for j, (h, record) in enumerate(zip(hists, records, strict=True)):
            need(
                record["identity"]["index"] == j
                and record["identity"]["map"] == sha(encode(list(h))),
                "replaced expert",
            )
            routed = prior.layer(record)
            row = layer(record["widths"], h)
            same([routed[k] for k in ("empty", "single", "pair")], row["sizes"])
            for name in ("sectors", "segments"):
                same(
                    row["before"][name],
                    sum(b[name] for b in routed["current"].values()),
                )
            corpus.append(
                dict(
                    panel=label,
                    layer=j,
                    identity=record["identity"]["map"],
                    requested=routed["requested"],
                    writer=routed["writer"],
                    **row,
                )
            )
    same(
        Counter(r["panel"] for r in corpus),
        {"original": 87, "expanded": 159, "heldout": 111},
    )
    return corpus


def layer(widths, counts):
    """Reconstruct assignment groups separately from the captured histogram."""
    h = [0] * 17
    by_expert = [0] * 256
    for e, lo, hi, d in expert_table.reference(counts):
        if d > 8:
            continue
        n = hi - lo + max(0, d)
        h[n] += 1
        by_expert[e] += int(n > 0)
    same(h, widths)
    same(by_expert, [(n + 15) // 16 for n in counts])
    a, b = sum(h[1:9]), sum(h[9:])
    pairs = 2 * (a + b)
    broadcasts = 2 * (a + 2 * b)

    def cost(form):
        unit = period.prices(form, False, 0)
        return {
            "sectors": broadcasts * unit[0][0] // 2 + pairs * unit[1][0] // 2,
            "segments": broadcasts * unit[0][1] // 2 + pairs * unit[1][1] // 2,
        }

    before = cost(period.ORIGINAL)
    trial = period.choices()
    after = cost(trial[0])
    same(after, cost(trial[1]))
    need(
        before["sectors"] - after["sectors"] == 4096 * (a + b)
        and before["segments"] - after["segments"] == 1024 * (a + b),
        "sector estimate mismatch",
    )
    return {
        "sizes": [h[0], a, b],
        "active": by_expert,
        "before": before,
        "after": after,
    }


def summarize(rows):
    need(bool(rows) and len({r["panel"] for r in rows}) == 1, "overlap")
    direct = Counter()
    for r in rows:
        layer = r["layer"] % 3
        for e, n in enumerate(r["active"]):
            if n:
                direct[layer, e] += n
    before = sum(r["before"]["sectors"] for r in rows)
    after = sum(r["after"]["sectors"] for r in rows)
    units = direct.total()
    need(before - after == units * 4096 and 0 < after < before, "unbalanced work")
    full = period.payback(0)["conversion"]
    first = sum(r["before"]["segments"] for r in rows)
    last = sum(r["after"]["segments"] for r in rows)
    return {
        "active_pairs": units,
        "touched": len(direct),
        "sectors": [before, after],
        "segments": [first, last],
        "saved": before - after,
        "after_full_conversion": before - after - 768 * full,
        "after_touched_conversion": before - after - len(direct) * full,
        "profitable_pairs": sum(n >= 19 for n in direct.values()),
        "break_even_pairs": sum(n == 18 for n in direct.values()),
        "passes_for_positive_full": 768 * full // (before - after) + 1,
        "positive_joint_lengths": [min(direct.values()), max(direct.values())],
    }


def analyze(raw):
    table = enumerate_all()
    records = population(raw)
    panels = {
        p: [r for r in records if r["panel"] == p]
        for p in ("original", "expanded", "heldout")
    }
    panels["primary55"] = panels["original"][:9]
    panels["fresh55"] = panels["heldout"][:3]
    results = {name: summarize(rows) for name, rows in panels.items()}
    return (
        dict(
            method=STUDY,
            anchors=[v.wire() for v in period.choices()[:2]],
            coverage=results,
            cases=len(records),
            layouts=sha(encode(table)),
            records=sha(encode(records)),
            interpretation="modelled_warp_requests_only",
            g2=False,
            **SHADOW,
        ),
        table,
        records,
    )
