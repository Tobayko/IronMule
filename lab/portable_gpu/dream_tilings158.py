"""Sharp column-work bounds from anonymous J16 expert labels.

No weights, measurements, device invocation or algorithm selection. Alternative
counts are feasible witnesses, never the missing original assignments.
"""

import json
import struct
from collections import Counter
from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_coverage134 as cov
from . import dream_shape121 as earlier
from . import route_fixture
from .dream_match import need

LABELS = "3069bce6a4dbf34711e5de1f24e0c9e84a301799406f6c71d0736a14ae94650c"
PACK = struct.Struct("<256H")
ROLES = ("minimum", "maximum", "fixture")


def divide(n, d):
    return (n + d - 1) // d


def inverse(columns, *, n=298, used=8, experts=256, tile=16):
    """Count complete expert histograms. Minimize and maximize half-width tiles.

    At prefix p, the number of grid seams already assigned is ceil(p/J).
    At the next prefix q, its increase and the tail bit together must
    equal ceil((q-p)/J). The next seam count leaves at most J choices for q.
    """
    need(
        all(type(v) is int for v in (n, used, experts, tile))
        and 1 <= n <= 298
        and 1 <= used <= experts <= 256
        and 2 <= tile <= 16
        and not tile % 2,
        "unsupported geometry",
    )
    total = n * used
    seams = divide(total, tile)
    need(
        type(columns) is list and len(columns) == seams + experts, "wrong column count"
    )
    destinations = columns[:seams]
    need(
        all(type(x) is int and 0 <= x < experts for x in destinations)
        and destinations == sorted(destinations),
        "invalid seam order",
    )
    counts = Counter(destinations)
    active = []
    steps = [{0: (1, 0, 0, None, None)}]
    assigned = 0
    for e, tail in enumerate(columns[seams:]):
        need(tail is None or type(tail) is int and tail == e, "invalid tail")
        assigned += counts[e]
        occupied = counts[e] + int(tail is not None)
        active.append(occupied)
        low = max(0, (occupied - 1) * tile + 1)
        high = min(n, occupied * tile)
        next_step = {}
        for q in range(
            max(0, (assigned - 1) * tile + 1), min(total, assigned * tile) + 1
        ):
            ways = 0
            lo = hi = lo_prev = hi_prev = None
            for p, (paths, small, large, _, _) in steps[-1].items():
                c = q - p
                if not low <= c <= high:
                    continue
                ways += paths
                cost = divide(c, tile // 2)
                if lo is None or small + cost < lo:
                    lo, lo_prev = small + cost, p
                if hi is None or large + cost > hi:
                    hi, hi_prev = large + cost, p
            if ways:
                next_step[q] = (ways, lo, hi, lo_prev, hi_prev)
        need(next_step, "infeasible route prefix")
        steps.append(next_step)
    need(total in steps[-1], "incomplete route")

    def witness(slot):
        p = total
        values = []
        for layer in reversed(steps[1:]):
            q = layer[p][slot]
            values.append(p - q)
            p = q
        need(p == 0, "broken predecessor")
        return values[::-1]

    ways, low, high, _, _ = steps[-1][total]
    return (
        {
            "histograms": ways,
            "active": sum(active),
            "busy": sum(v > 0 for v in active),
            "lower": low,
            "upper": high,
        },
        witness(3),
        witness(4),
    )


def map_counts(counts, width):
    """Independent forward map matching the mmid.cu seam and tail loops."""
    slots = sum(counts)
    seam_count = divide(slots, width)
    labels = [None] * (seam_count + len(counts))
    start = 0
    for e, c in enumerate(counts):
        end = start + c
        while start < end:
            stop = min(end, start + width)
            index = divide(start, width)
            if stop <= index * width:
                index = seam_count + e
            need(labels[index] is None, "collision")
            labels[index] = e
            start = stop
    need(None not in labels[:seam_count], "missing seam")
    return labels


def old_counts(columns):
    counts = [0] * 256
    for e, start, stop, _ in route_fixture.reconstruct(columns):
        counts[e] += stop - start
    return counts


def check(counts, labels):
    need(
        len(counts) == 256
        and all(type(v) is int and 0 <= v <= 298 for v in counts)
        and sum(counts) == 2384
        and map_counts(counts, 16) == labels,
        "unverified route",
    )
    # Assign the slots for each expert consecutively around a ring of n
    # tokens. Each token sees eight experts, with no possible repeat.
    order = bytes(x for x, c in enumerate(counts) for _ in range(c))
    need(all(len(set(order[i::298])) == 8 for i in range(298)), "duplicate top eight")
    return sum(divide(c, 8) for c in counts)


def loads(j, active):
    """Stock fused gate/up source loop counts. No latency or DRAM model."""
    need(j in (8, 16) and type(active) is int and active > 0, "invalid tile")
    repeats = 8 * 8 * active  # eight y blocks and eight K iterations
    return {
        "columns": j * active,
        "x_stages": repeats,
        "y_words": 2 * repeats * 256 * divide(36 * j, 256),
    }


def fold(rows):
    need(bool(rows), "empty group")
    t = sum(r["active"] for r in rows)
    out = {
        "layers": len(rows),
        "live16": t,
        "inactive16": 405 * len(rows) - t,
        "fixed8": sum(r["lower"] == r["upper"] for r in rows),
        "j16": loads(16, t),
        "j8": {
            k: loads(8, sum(r[k] for r in rows))
            for k in ("lower", "upper", "chosen_by_fixture")
        },
        "forced_more_x": sum(r["lower"] > r["active"] for r in rows),
        "forced_fewer_columns": sum(r["upper"] < 2 * r["active"] for r in rows),
    }
    compare = Counter()
    for r in rows:
        pivot = 3 * r["active"]
        lo, hi = 2 * r["lower"], 2 * r["upper"]
        compare[
            "strictly_less"
            if hi < pivot
            else "strictly_more"
            if lo > pivot
            else "both_signs"
            if lo < pivot < hi
            else "boundary"
        ] += 1
    out["y_word_sign"] = dict(compare)
    return out


def layers(raw):
    need(type(raw) is bytes and sha(raw) == LABELS, "foreign label source")
    groups = json.loads(raw)
    need(
        list(groups) == ["train", "holdout"]
        and all(len(v) == 117 for v in groups.values()),
        "route halves",
    )
    for group, rows in groups.items():
        for i, (height, columns) in enumerate(rows):
            need(height == 8, "different row grid")
            yield group, i, columns


def solve(raw):
    rows = []
    data = bytearray()
    for group, i, columns in layers(raw):
        summary, minimum, maximum = inverse(columns)
        fixture = old_counts(columns)
        low, high, chosen = [check(c, columns) for c in (minimum, maximum, fixture)]
        need(
            low == summary["lower"] <= chosen <= summary["upper"] == high,
            "unmatched completion",
        )
        for c in (minimum, maximum, fixture):
            data.extend(PACK.pack(*c))
        rows.append({"half": group, "index": i, "chosen_by_fixture": chosen, **summary})
    return rows, bytes(data)


def summary(rows):
    return {k: fold([r for r in rows if r["half"] == k]) for k in ("train", "holdout")}


def cpu(raw):
    """Authenticated CPU histogram only. Expert order and GPU routing are absent."""
    need(sha(raw) == earlier.CPU["routed.json"], "different CPU record")
    doc = earlier.history.source.PARSE(raw)
    rows = []
    for row in doc["records"]:
        earlier.history.check.trace(row)
        n = 2 * row["case"][2]
        for i, op in enumerate(row["ops"][:6]):
            counts = list(earlier.history.check.widths(op["widths"], n).elements())
            active = earlier.features(n, counts)["active"]
            rows.append(
                {
                    "width": n,
                    "op": i,
                    "j8_active": active,
                    "j16_active": sum(divide(x, 16) for x in counts),
                    "hist": sha(encode(counts)),
                    "j8": loads(8, active),
                    "j16": loads(16, sum(divide(x, 16) for x in counts)),
                }
            )
    return rows


def observed(raw, reference):
    """Require the actual stock fused SM86 grid separately at both widths."""
    need(sha(raw) == cov.PROFILE, "unexpected profile")
    waves = cov.routes._reference(reference)["waves"]
    result = Counter()
    with ZipFile(BytesIO(raw)) as z:
        for label, ref in sorted(waves.items()):
            data = json.loads(z.read(label + ".json"))
            for shape, b in zip(cov.trace.calls(ref), data["batches"], strict=True):
                n = shape["prompt"]
                if n not in (110, 298):
                    continue
                need(all(b[k] == v for k, v in shape.items()), "marker shape")
                j = 8 if n == 110 else 16
                grid = [256 + 8 * n // j, 8, 1]
                entries = [
                    data["symbols"][idx]
                    for _, _, idx in b["events"]
                    if data["symbols"][idx][0].startswith(
                        "void mul_mat_q<(ggml_type)12,"
                    )
                ]
                need(
                    len(entries) == 39
                    and all(
                        name.startswith(
                            f"void mul_mat_q<(ggml_type)12, {j}, false, (ggml_prec)30, true, false>("
                        )
                        and g == grid
                        and block == [32, 8, 1]
                        for name, g, block in entries
                    ),
                    "different Q4_K dispatch",
                )
                result[str(n)] += len(entries)
    need(result == {"110": 468, "298": 234}, "missing signature")
    return dict(result)
