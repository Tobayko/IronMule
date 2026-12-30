"""Synthesize a grid-local Q4_K packing rule from compact expert intervals.

The original mapper stores a terminal record for every expert and one
record for every eight-column seam. Neither an extra kernel nor a host read
is necessary to distinguish a partner at the end of a run.
"""

import json
from collections import Counter

from ironmule._experience_store import sha

from . import dream_mma234 as reference
from . import dream_support201 as ranks
from .dream_match import need

WIDTH = 8
EXPERTS = 256
X_BYTES = 8 * 128 * 8 * 144
Y_BYTES = 8 * 16 * 144
OUTPUT_BYTES = 512 * 4
STATIC_X = 40992 - 8 * 4 - 512 * 4
CAP = 42048


def shared(together):
    need(type(together) is int and 1 <= together <= 32, "invalid cluster")
    return STATIC_X + 4 * together * WIDTH * (1 + 36)


def lower(maximum=CAP):
    """Derive the zero-based terminal predicate under the shared memory constraint.

    Exactly one CTA owns each maximal group, anchored at its highest live
    descriptor. A group can end at an unaligned terminal record. Prove the
    expression for every possible distance, including one-column tails.
    """
    need(
        type(maximum) is int and 40992 <= maximum <= CAP,
        "unsupported resource envelope",
    )
    width = max(i for i in range(1, 33) if shared(i) <= maximum)
    owners = [d for d in range(256) if d // WIDTH % width == 0]
    masks = [
        mask
        for mask in range(256)
        if [v for v in range(256) if v & mask == 0] == owners
    ]
    need(
        len(masks) == 1 and shared(width) <= maximum < shared(width + 1),
        "no exact terminal predicate",
    )
    return {
        "columns": WIDTH,
        "group": width,
        "mask": masks[0],
        "shared": shared(width),
        "vector_bytes": 16,
        "vectors_per_column": 9,
        "terminal_cases": len(owners),
    }


def selection(raw):
    return ranks.unpack(raw["ranks201.bin"], json.loads(raw["source201.json"]))


def inputs(raw, *, held):
    """Hold the entire (1,1) pairing out of this derivation, including its replicas."""
    seen = set()
    for (mode, a, b, rep), layers in selection(raw).items():
        if mode not in ("equal", "mixed") or ((a, b) == (1, 1)) != held:
            continue
        for layer, ids in enumerate(layers):
            key = (mode, layer, sha(ids))
            if key not in seen:
                yield f"{mode}-{a}{b}-{rep}-{layer}", ids
                seen.add(key)


def plan(raw):
    """Only estimate reuse of logical weights. No cache-hit, speed or adoption claim."""
    ops = lower()
    need(ops["group"] == 2, "no shared capacity for an extra fragment")
    examples = []
    for tag, values in inputs(raw, held=False):
        hist = Counter(values)
        active = sum((count + 7) // 8 for count in hist.values())
        merged = sum((count + 15) // 16 for count in hist.values())
        examples.append(
            {
                "case": tag,
                "digest": sha(values),
                "active": active,
                "saved": active - merged,
            }
        )
    n = sum(v["active"] for v in examples)
    savings = sum(v["saved"] for v in examples)
    need(
        n > savings > 0 and any(v["saved"] == 0 for v in examples),
        "missing contrasting evidence",
    )
    return {
        "ranks": sha(raw["ranks201.bin"]),
        "examples": examples,
        "lowering": ops,
        "original_logical_q4_bytes": n * X_BYTES,
        "removable_logical_q4_bytes": savings * X_BYTES,
        "no_pair_behavior": "single_J8",
        "device_measurement": False,
        "service_transfer": None,
        "launch_authorized": False,
        "adopt": False,
    }


def oracle(ids):
    """Generate an independent grouping by walking each expert's bins from the right."""
    need(
        type(ids) is bytes
        and 16 <= len(ids) <= 2048
        and len(ids) % 8 == 0
        and all(len(set(ids[i : i + 8])) == 8 for i in range(0, len(ids), 8)),
        "unsupported routed input",
    )
    counts, packet = reference.mapping(ids)
    table = packet[1]
    shapes = {}
    total = 0
    for i, (expert, start, end, pad) in enumerate(table):
        need(start <= end and pad == 0, "unexpected tile")
        if start < end:
            need((expert, start) not in shapes, "duplicate tile")
            shapes[expert, start] = (i, end)
            total += 1
    plan = [(-1, 0, 0)] * len(table)
    start = 0
    pairs = 0
    distant = 0
    for expert, count in enumerate(counts):
        end = start + count
        anchors = list(range(start, end, WIDTH))
        while anchors:
            last = anchors.pop()
            owner, high = shapes[expert, last]
            base = last
            if anchors:
                base = anchors.pop()
                other, stop = shapes[expert, base]
                need(stop == last == base + WIDTH, "broken neighboring intervals")
                pairs += 1
                distant += abs(other - owner) > 1
            plan[owner] = (expert, base, high)
        start = end
    live = [item for item in plan if item[0] >= 0]
    need(
        start == len(ids)
        and len(live) == sum((n + 15) // 16 for n in counts) == total - pairs
        and sum(hi - lo for _, lo, hi in live) == len(ids),
        "incorrect merged grid",
    )
    return (
        packet,
        plan,
        {
            "active": total,
            "pairs": pairs,
            "distant": distant,
            "columns": len(ids),
            "logical_x_before": total * X_BYTES,
            "logical_x_after": (total - pairs) * X_BYTES,
            "live_y": len(ids) * Y_BYTES,
            "output_bytes": len(ids) * OUTPUT_BYTES,
            "warp_mma_before_and_after": total * 8 * 8 * 64,
        },
    )
