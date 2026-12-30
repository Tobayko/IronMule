"""Recover disjoint same-marker controls for the archived 39 expert calls."""

import json
from collections import Counter
from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_cost119 as cost
from . import dream_dual183 as reader
from . import dream_fixup151 as dense
from . import dream_reuse173 as paired
from .dream_match import need

ROLES = ("q4", "q5", "pre", "post")
PREVIOUS = {
    "positions.json": "36dfa9b078bcd1e15cd921dd28da18def7f43b6c7325843da90dc7fdef28d056",
    "transfer.json": "dee97702d6c7686c52a05c9e994ffe4b36fda0fbf9a1782a85f2565b10f90ec7",
}


def geometry(width):
    """Padding gives two unique triples even when matrix launch sizes collide."""
    expected = Counter()
    for (k, m), count in dense.f.cases().items():
        j, _, grid = dense.f.config(width, k, m)
        expected[dense.key(grid, j, m % 128 != 0, (k + 511) // 512)] += count
    need(sum(expected.values()) == 307, "dense inventory")
    return expected


def align(anchors, before, after, end):
    """Pair by strict bracketing before consulting any durations."""
    need(len(anchors) == len(after) == 39 and len(before) == 40, "incomplete controls")
    for j, start in enumerate(anchors):
        stop = anchors[j + 1] if j < 38 else end
        need(
            0 <= before[j]
            and before[j] + 3 <= start
            and start + 6 <= after[j]
            and after[j] + 3 <= before[j + 1]
            and before[j + 1] + 3 <= stop,
            "misplaced control",
        )


def extract(batch, symbols, width):
    prior = cost.account(batch, symbols)
    n = prior["width"]
    events = batch["events"]
    seq = [symbols[e[2]] for e in events]
    parts = reader.layout(seq, n, width)
    anchors = sorted(i for i, role in parts.items() if role == "q4_map")
    observed = Counter()
    dense_at = {1: [], 8: []}
    for i, (name, grid, _) in enumerate(seq):
        if not name.startswith("void mul_mat_q<(ggml_type)8,"):
            continue
        need(i > 0 and i + 1 < len(seq), "partial triple")
        match = cost.SYMBOL.match(name)
        conv, launch, block = seq[i - 1]
        need(
            match
            and match[5] == ", false, false"
            and conv.startswith(dense.CONVERTER)
            and block == [128, 1, 1]
            and len(launch) == 3
            and type(launch[1]) is int
            and launch == [n, launch[1], 1],
            "foreign dense triple",
        )
        pad = launch[1]
        observed[dense.key(grid[0], int(match[3]), match[4] == "true", pad)] += 1
        if pad in dense_at:
            dense_at[pad].append(i - 1)
    need(observed == geometry(n), "changed dense geometry")
    pre, post = dense_at[8], dense_at[1]
    align(anchors, pre, post, len(events))
    # Each record keeps disjoint phases. Matrix-only and full costs are
    # alternative views of the same phases, never added to one another.
    occupied = set()

    def take(first):
        slots = range(first, first + 3)
        need(occupied.isdisjoint(slots), "reused event")
        occupied.update(slots)
        return [events[i][1] for i in slots]

    roles = {
        name: [take(i) for i in offsets]
        for name, offsets in zip(
            ROLES, (anchors, [i + 3 for i in anchors], pre[:-1], post), strict=True
        )
    }
    suffix = take(pre[-1])
    other = sum(t for i, (_, t, _) in enumerate(events) if i not in occupied)
    gap = prior["clocks"]["uncovered"]
    total = sum(sum(t) for v in roles.values() for t in v) + sum(suffix) + other + gap
    need(
        len(occupied) == 471
        and total == prior["span"]
        and all(
            sum(t[2] for t in roles[k]) == prior["clocks"][k] for k in ("q4", "q5")
        ),
        "unbalanced clock",
    )
    return {
        "width": n,
        "roles": roles,
        "suffix": suffix,
        "other_ns": other,
        "gap_ns": gap,
        "span_ns": total,
        "events": sha(encode(events)),
    }


def inspect(profile, reference, device):
    need(
        sha(profile) == reader.cov.PROFILE
        and encode(paired.inspect(profile, reference)) == device.rstrip(b"\n"),
        "foreign trace",
    )
    waves = reader.cov.routes._reference(reference)["waves"]
    rows = []
    with ZipFile(BytesIO(profile)) as z:
        for label, ref in sorted(waves.items()):
            w = json.loads(z.read(label + ".json"))
            for k, (batch, shape) in enumerate(
                zip(w["batches"], reader.cov.trace.calls(ref), strict=True)
            ):
                need(all(batch[key] == v for key, v in shape.items()), "marker shape")
                if shape["prompt"]:
                    rows.append(
                        {
                            "label": label,
                            "index": k,
                            **extract(batch, w["symbols"], ref["width"]),
                        }
                    )
    need(Counter(r["width"] for r in rows) == cost.WIDTHS, "missing markers")
    return rows


def reconcile(rows, raw):
    """Check all four projections against retained clocks and V188 vectors."""
    need(all(sha(raw[k]) == v for k, v in PREVIOUS.items()), "different predictions")
    earlier = json.loads(raw["positions.json"])
    transfer = json.loads(raw["transfer.json"])
    need(
        transfer["frozen"] == PREVIOUS["positions.json"]
        and earlier["priority_zero_based"] == [0, 2, 1, 3],
        "different fit",
    )
    expected = {}
    for entry in earlier["rows"]:
        expected[entry["label"], entry["index"], "q4", 110] = entry["q4_ns"]
    for key, group in transfer["by_shape"].items():
        role, n = key.split("_")
        for entry in group:
            expected[entry["label"], entry["index"], role, int(n)] = entry[
                "durations_ns"
            ]
    paired_rows = {
        (r["label"], r["index"]): r
        for r in json.loads(raw["device173.json"])["markers"]
    }
    need(
        len(rows) == 76 and len(expected) == 152 and len(paired_rows) == 12,
        "incomplete comparison",
    )
    for r in rows:
        a, k, n = r["label"], r["index"], r["width"]
        roles = r["roles"]
        need(
            type(k) is int
            and type(n) is int
            and set(roles) == set(ROLES)
            and all(len(v) == 39 for v in roles.values())
            and all(
                len(t) == 3 and all(type(x) is int and x > 0 for x in t)
                for v in [*roles.values(), [r["suffix"]]]
                for t in v
            )
            and all(
                type(r[x]) is int and r[x] >= 0
                for x in ("other_ns", "gap_ns", "span_ns")
            ),
            "invalid clock group",
        )
        need(
            sum(sum(t) for v in roles.values() for t in v)
            + sum(r["suffix"])
            + r["other_ns"]
            + r["gap_ns"]
            == r["span_ns"],
            "clock mismatch",
        )
        for role in ("q4", "q5"):
            need(
                [t[2] for t in roles[role]] == expected.pop((a, k, role, n), None),
                "foreign ordinal",
            )
        if n == 110:
            m = paired_rows.pop((a, k), None)
            need(
                m
                and m["events"] == r["events"]
                and r["span_ns"] == m["span_ns"]
                and r["gap_ns"] == m["partition_ns"]["uncovered"]
                and all(
                    sum(t[i] for t in roles[role])
                    == m["partition_ns"][role + "_" + part]
                    for i, part in enumerate(("helper", "prepare", "matrix"))
                    for role in ("q4", "q5")
                ),
                "foreign 55 pair",
            )
    need(not expected and not paired_rows, "unused observation")
