"""Diagnose J8 fixture coverage. A projected CPU histogram is never a GPU trace."""

import struct
from functools import lru_cache

from ironmule._experience_store import encode, sha

from . import dream_expert110_memory as history
from . import profile_panel as panel
from .dream_match import need

ROWS = panel.LENGTHS + (29,)
CPU = {
    k: history.PINS[k]
    for k in ("stock.json", "reference.json", "split.json", "routed.json")
}
SUFFIX = "b797a0fbac3c8e3156215a4d47b7131095e42131ca6574158d3783d4cb9b1e60"


def bounds(n, busy, *, k=8, tile=8):
    """Tight count of nonempty tiles with k distinct experts per token.

    Each additional tile needs one more full tile's worth of routes above
    the one-route minimum. For the lower bound spend all full-width
    capacities before paying for the final partial tiles.
    """
    need(
        all(type(v) is int and 1 <= v <= 256 for v in (n, busy, k, tile))
        and k <= busy <= k * n,
        "impossible fanout",
    )
    total = n * k
    full, rem = divmod(n, tile)
    if not full:
        # Every nonempty expert fits in exactly one tile.
        return busy, busy
    if total > full * tile * busy:
        lo = full * busy + (total - full * tile * busy + rem - 1) // rem
    else:
        lo = max(busy, (total + tile - 1) // tile)
    hi = busy + min((total - busy) // tile, busy * ((n - 1) // tile))
    need(lo <= hi, "inconsistent tile bounds")
    return lo, hi


def construct(n, busy, active):
    """Produce a witness at *any* feasible count, including both endpoints."""
    lo, hi = bounds(n, busy)
    need(type(active) is int and lo <= active <= hi, "unattainable tile count")
    q, r = divmod(active, busy)
    tiles = [q + int(i < r) for i in range(busy)]
    counts = [8 * (v - 1) + 1 for v in tiles]
    left = 8 * n - sum(counts)
    for i, t in enumerate(tiles):
        extra = min(left, min(n, 8 * t) - counts[i])
        counts[i] += extra
        left -= extra
    need(left == 0 and sum((c + 7) // 8 for c in counts) == active, "bad endpoint")
    return counts + [0] * (256 - busy)


def features(n, counts):
    need(
        type(n) is int
        and 0 < n <= 256
        and len(counts) == 256
        and all(type(x) is int and 0 <= x <= n for x in counts)
        and sum(counts) == 8 * n,
        "invalid histogram",
    )
    busy = sum(c > 0 for c in counts)
    active = sum((c + 7) // 8 for c in counts)
    lo, hi = bounds(n, busy)
    need(lo <= active <= hi and n <= active <= 256 + n, "impossible projection")
    return {
        "busy": busy,
        "active": active,
        "unused": 256 + n - active,
        "full": sum(c // 8 for c in counts),
        "peak": max(counts),
        "lower": lo,
        "upper": hi,
        "hist": sha(encode(sorted(counts))),
    }


def packet(n, counts):
    """Synthetic top-eight incidence, seam table and stable destination order.

    Consecutive slots round-robin over n tokens. No run exceeds n, so a
    token never revisits an expert. No original labels or picks are inferred.
    """
    features(n, counts)
    by_token = [[] for _ in range(n)]
    table = [None] * (n + 256)
    pos = 0
    for e, count in enumerate(counts):
        end = pos + count
        for i in range(pos, end):
            by_token[i % n].append(e)
        tail = end
        for low in range(pos, end, 8):
            high = min(end, low + 8)
            seam = (low + 7) // 8
            if seam * 8 < high:
                need(table[seam] is None, "seam collision")
                table[seam] = [e, low, high, 0]
            else:
                tail = low
        table[n + e] = [e, tail, end, 0]
        pos = end
    need(all(len(v) == len(set(v)) == 8 for v in by_token), "repeated selection")
    return scatter(by_token, table)


def scatter(by_token, table):
    n = len(by_token)
    labels = [e for row in by_token for e in row]
    dst = sorted(range(8 * n), key=labels.__getitem__)
    inverse = [0] * (8 * n)
    for i, d in enumerate(dst):
        inverse[d] = i
    return by_token, table, dst, inverse


def verify(n, counts, data):
    """Independent decode from each destination back to its token and rank."""
    target = features(n, counts)
    tokens, table, dst, inverse = data
    size = 8 * n
    need(
        len(tokens) == n
        and len(table) == 256 + n
        and len(dst) == len(inverse) == size
        and all(
            len(r) == len(set(r)) == 8
            and all(type(e) is int and 0 <= e < 256 for e in r)
            for r in tokens
        ),
        "routing dimensions",
    )
    need(
        all(type(i) is int and 0 <= i < size for i in dst + inverse)
        and all(inverse[d] == i for i, d in enumerate(dst)),
        "scatter inverse",
    )
    mapped = [tokens[d // 8][d % 8] for d in dst]
    need(
        mapped == [e for e, c in enumerate(counts) for _ in range(c)]
        and all(
            mapped[i] != mapped[i - 1] or dst[i] > dst[i - 1] for i in range(1, size)
        ),
        "unstable scatter",
    )
    # Recover tile locations from expert endpoints, not from tile IDs.
    start = 0
    expected = [None] * (256 + n)
    for e, count in enumerate(counts):
        end = start + count
        while min(start + 8, end) > 8 * ((start + 7) // 8):
            high = min(start + 8, end)
            expected[(start + 7) // 8] = [e, start, high, 0]
            start = high
        expected[n + e] = [e, start, end, 0]
        start = end
    need(
        encode(table) == encode(expected)
        and sum(t[2] > t[1] for t in table) == target["active"],
        "seam or tail",
    )
    return sha(encode(data))


def panel_table(n, counts):
    # The historic isolated generator zeroed unused expert records.
    table = packet(n, counts)[1]
    for e, c in enumerate(counts):
        if not c:
            table[n + e] = [0] * 4
    return table


@lru_cache(maxsize=11, typed=True)
def patterns(n):
    """Use only the original J8 descriptors. Recreate the pinned V42 suffix."""
    need(type(n) is int and n in ROWS, "not in isolated fixtures")
    if n == 29:
        cases = []
        for i, sizes in enumerate(
            (
                [n] * 8,
                panel._split(8 * n, [1, 7, 8, 9], 17),
                panel._split(8 * n, list(range(1, 9)), 11),
            )
        ):
            labels = sorted((37 * j + 83 * i) % 255 for j in range(len(sizes) - 1)) + [
                255
            ]
            spec = dict(zip(labels, sizes, strict=True))
            cases.append(panel_table(n, [spec.get(e, 0) for e in range(256)]))
        raw = struct.pack("<I", n) + b"".join(
            struct.pack("<4i", *r) for a in cases for r in a
        )
        need(sha(raw) == SUFFIX, "wrong suffix geometry")
    else:
        cases = panel.cases(n).tolist()
    result = []
    for table in cases:
        counts = [0] * 256
        for e, a, b, _ in table:
            counts[e] += b - a
        need(panel_table(n, counts) == table, "unmatched fixture")
        result.append(tuple(counts))
    return tuple(result)


def support(n, counts):
    """Marginal support is necessary but insufficient for extrapolation."""
    x = features(n, counts)
    samples = [features(n, c) for c in patterns(n)] if n in ROWS else []
    outside = []
    for key in ("active", "busy", "full", "peak"):
        vals = [row[key] for row in samples]
        if vals and not min(vals) <= x[key] <= max(vals):
            outside.append(key)
    exact = any(row["hist"] == x["hist"] for row in samples)
    return {
        "has_width": bool(samples),
        "outside": outside,
        "exact": exact,
        "status": "missing_width"
        if not samples
        else "outside"
        if outside
        else "histogram_only"
        if exact
        else "marginal_only",
        "timing_forecast": None,
        "eligible": False,
    }


def permute(n, counts):
    """Relabel experts without moving a single choice to another token or rank."""
    new = [(37 * i + 83) % 256 for i in range(256)]
    old = [new.index(i) for i in range(256)]
    moved = [counts[i] for i in old]
    tokens = packet(n, counts)[0]
    labels = [[new[e] for e in row] for row in tokens]
    need([[old[e] for e in row] for row in labels] == tokens, "changed route")
    return moved, scatter(labels, packet(n, moved)[1])


def challenges(n, counts):
    """Separate changing active work from relabelling a fixed histogram."""
    target = features(n, counts)
    base = sorted(counts, reverse=True)
    relabel, changed = permute(n, base)
    result = {}
    for name, c in (
        ("canonical", base),
        ("permuted", relabel),
        ("minimum", construct(n, target["busy"], target["lower"])),
        ("maximum", construct(n, target["busy"], target["upper"])),
    ):
        data = changed if name == "permuted" else packet(n, c)
        result[name] = {
            "active": features(n, c)["active"],
            "packet": verify(n, c, data),
        }
    return result


def audit(raw):
    need({k: sha(v) for k, v in raw.items()} == CPU, "changed CPU trace")
    need(
        sha(encode([patterns(n) for n in ROWS]))
        == "9f4e8bc761b9870bde10c5f747770a503bcd6a703532be2bebaafec053fe2b78",
        "fixture drift",
    )
    docs = {k: history.source.PARSE(v) for k, v in raw.items()}
    trace = docs["routed.json"]
    history.check.panel(
        trace,
        "trace",
        docs["stock.json"]["identity"],
        docs["split.json"]["binary"],
        history.check.CASES,
        (1,),
        docs["reference.json"],
    )
    rows = []
    for row in trace["records"]:
        history.check.trace(row)
        n = 2 * row["case"][2]
        for i, op in enumerate(row["ops"][:6]):
            hist = history.check.widths(op["widths"], n)
            counts = list(hist.elements())
            rows.append(
                dict(
                    n=n,
                    index=i,
                    **features(n, counts),
                    support=support(n, counts),
                    challenge=challenges(n, counts),
                )
            )
    limits = [bounds(110, m) for m in range(8, 257)]
    return dict(
        source=CPU,
        observations=rows,
        distinct_histograms=len({r["hist"] for r in rows}),
        active_range=[min(a for a, b in limits), max(b for a, b in limits)],
        patterns={str(n): [features(n, c) for c in patterns(n)] for n in ROWS},
        observed_gpu_routes=False,
        transfer=None,
        next="pause",
        **history.p.plan.DENY,
    )
