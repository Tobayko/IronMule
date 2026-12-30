"""Sharp bounds for pairs of selections of the same expert in the old J16 trace."""

import json
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_matched190 as match
from .dream_match import need


def pairs(counts):
    return sum(c * (c - 1) // 2 for c in counts)


def extrema(columns, *, n=298, used=8, experts=256, width=16):
    """State is padding remaining to the next grid boundary, not a row ID.

    If a and b are the old and new padding and s boundaries belong to
    this expert, it has s*width + a - b assignments. The observed tail
    is active iff a > b. Only nonnegative counts up to n are possible.
    """
    need(
        all(type(v) is int for v in (n, used, experts, width))
        and 1 <= n <= 298
        and 1 <= used <= experts <= 256
        and 1 <= width <= 16,
        "unsupported layout",
    )
    slots = n * used
    seams = (slots + width - 1) // width
    need(type(columns) is list and len(columns) == seams + experts, "wrong layout")
    prefix = columns[:seams]
    need(
        all(type(e) is int and 0 <= e < experts for e in prefix)
        and prefix == sorted(prefix),
        "bad seam",
    )
    hits = Counter(prefix)
    history = [{0: (1, 0, 0, None, None)}]
    for e, tail in enumerate(columns[seams:]):
        need(tail is None or type(tail) is int and tail == e, "bad tail")
        layer = {}
        for b in range(width):
            ways = 0
            lo = hi = left = right = None
            for a, (count, small, large, _, _) in history[-1].items():
                c = width * hits[e] + a - b
                if (a > b) != (tail is not None) or c < 0 or c > n:
                    continue
                add = c * (c - 1) // 2
                ways += count
                if lo is None or small + add < lo:
                    lo = small + add
                    left = a
                if hi is None or large + add > hi:
                    hi = large + add
                    right = a
            if ways:
                layer[b] = (ways, lo, hi, left, right)
        need(layer, "impossible prefix")
        history.append(layer)
    end = (-slots) % width
    need(end in history[-1], "incomplete route")
    ways, low, high, _, _ = history[-1][end]

    def trace(which):
        b = end
        counts = []
        for e in reversed(range(experts)):
            a = history[e + 1][b][which]
            counts.append(width * hits[e] + a - b)
            b = a
        counts.reverse()
        # Forward replay names every seam and tail. A cyclic deal of the
        # sorted positions to n tokens is legal since no count exceeds n.
        need(
            b == 0
            and sum(counts) == slots
            and max(counts) <= n
            and match.labels.map_counts(counts, width) == columns,
            "witness failed",
        )
        return counts

    left, right = trace(3), trace(4)
    need(pairs(left) == low <= high == pairs(right), "wrong extrema")
    return ways, low, high, left, right


def report(raw):
    need(
        all(
            sha(raw[k]) == match.origin.PINS[k]
            for k in ("routes158.json", "bounds158.json")
        ),
        "unbound labels",
    )
    old = json.loads(raw["bounds158.json"])["rows"]
    runs = []
    for (half, i, cols), prior in zip(
        match.labels.layers(raw["routes158.json"]), old, strict=True
    ):
        ways, low, high, a, b = extrema(cols)
        need(
            (half, i, ways) == (prior["half"], prior["index"], prior["histograms"]),
            "inverse disagreement",
        )
        if i % 39 == 0:
            runs.append(
                {
                    "seed": (13 if half == "train" else 16) + i // 39,
                    "lower": [],
                    "upper": [],
                    "witness": [],
                }
            )
        run = runs[-1]
        run["lower"].append(low)
        run["upper"].append(high)
        run["witness"].append(sha(encode([a, b])))
    for run in runs:
        edges = match.bounded(run["lower"], run["upper"])
        run["interval"] = edges
        lo, hi = edges["minimum"], edges["maximum"]
        run["direction"] = (
            "higher"
            if sum(lo["first"]) * match.UNIT > sum(lo["late_x72"])
            else "lower"
            if sum(hi["first"]) * match.UNIT < sum(hi["late_x72"])
            else "undetermined"
        )
    return {
        "runs": runs,
        "maps": len(old),
        "new_labels": 0,
        "device_time": None,
        "linked_to_v77": False,
    }
