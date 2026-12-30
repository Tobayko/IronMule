"""Is the early excess universal even across warmed replays of a fixed J8 graph?"""

import zlib
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_domain124_memory as origin
from . import dream_estimate122 as older
from .dream_match import need

panel = older.panel
LIMIT = Fraction(13, 10)


def ratio(values):
    """Compare four early observations to 10, 9, 9, 9 later ones, without trimming."""
    need(
        len(values) == 41
        and all(type(x) in (float, int) and 0 < x < 1e9 for x in values),
        "incomplete graph series",
    )
    parts = [v.as_integer_ratio() for v in values]
    scale = max(b for a, b in parts)
    ns = [a * (scale // b) for a, b in parts]
    later = sum((90 // len(ns[j::4])) * sum(ns[j::4]) for j in range(4, 8))
    return Fraction(90 * sum(ns[:4]), later)


def hypotheses(n):
    rows = []
    for i, c in enumerate(panel.geometry.patterns(n)):
        tiles = panel.geometry.panel_table(n, c)
        active = sum(b > a for _, a, b, _ in tiles)
        need(active == sum((x + 7) // 8 for x in c), "active count")
        rows.append(
            {"position": i, "active": active, "pairs": sum(x * (x - 1) // 2 for x in c)}
        )
    return rows


def sign(x):
    return int(x > 0) - int(x < 0)


def forecast(rows, i, j):
    # Positive means the first pattern is expected to be faster.
    return {
        "position": sign(j - i),
        "active": sign(rows[j]["active"] - rows[i]["active"]),
        "reuse": sign(rows[i]["pairs"] - rows[j]["pairs"]),
    }


def contrast(group, rows):
    need(
        set(group) == {"A", "AA", "B"} and all(len(v) == 3 for v in group.values()),
        "missing arms",
    )
    result = []
    for i, j in combinations(range(3), 2):
        a, b = [(group["A"][k], group["AA"][k]) for k in (i, j)]
        envelope = int(max(a) < min(b)) - int(max(b) < min(a))
        result.append(
            {
                "expected": forecast(rows, i, j),
                "separated": envelope,
                "actual": {k: sign(v[j] - v[i]) for k, v in group.items()},
            }
        )
    return result


def census(comparisons):
    totals = Counter()
    for c in comparisons:
        totals["pairs"] += 1
        e = c["expected"]
        totals["separated"] += int(c["separated"] != 0)
        if e["active"] * e["reuse"] < 0:
            totals["opposed"] += 1
            if c["separated"]:
                totals["opposed_separated"] += 1
                totals["favor_tiles"] += int(c["separated"] == e["active"])
        if e["active"] == 0 and e["reuse"] != 0:
            totals["equal_active"] += 1
        if e["active"] != e["position"]:
            totals["not_position"] += 1
        for key, direction in e.items():
            totals[key + "_ties"] += int(not direction)
            if direction:
                for arm, actual in c["actual"].items():
                    totals[key + "_" + arm] += int(actual == direction)
                totals[key + "_strict"] += int(c["separated"] == direction)
    return dict(totals)


def summary(rows):
    need(rows, "empty split")
    return {
        "cells": len(rows),
        "series_per_arm": sum(r["series"] for r in rows),
        "both": sum(r["both"] for r in rows),
        "bounds_ppm": {
            arm: [min(r[arm] for r in rows), max(r[arm] for r in rows)]
            for arm in ("A", "AA")
        },
    }


def review(data, receipt):
    need(
        sha(data) == origin.INPUTS["panels122.z"] == receipt["input"]
        and receipt["panels"] == list(panel.ALL)
        and receipt["manifests"] == list(panel.BUILDS),
        "unrelated graph witnesses",
    )
    rows = older.read(data)
    raw = zlib.decompress(data)
    need(
        sha(raw) == receipt["raw"] == older.STREAM
        and len(raw) == receipt["size"] == 805896
        and receipt["series"] == 3 * len(rows)
        and receipt["clocks"] == 41 * receipt["series"],
        "incomplete graph stream",
    )
    features = {str(n): hypotheses(n) for n in panel.geometry.ROWS}
    offset = 0
    ratios = defaultdict(list)
    groups = defaultdict(dict)
    modes = defaultdict(list)
    schedule = ((i, *s) for i, r in enumerate(panel.ALL) for s in panel.schedule(r))
    for (device, n, block, order, arm, mode), row in zip(schedule, rows, strict=True):
        need(
            (panel.ALL[device], n, block, order, arm)
            == tuple(row[k] for k in ("receipt", "n", "block", "order", "arm")),
            "order mismatch",
        )
        arms = groups[device, n, block, order, mode]
        need(arm not in arms, "duplicate arm")
        arms[arm] = row["us"]
        for median_us in row["us"]:
            series = panel.CLOCK.unpack_from(raw, offset)
            offset += panel.CLOCK.size
            need(median(series) == median_us, "wrong series")
            if arm == "B":
                modes[mode].append(ratio(series))
            else:
                ratios[device, n, arm].append(ratio(series))
    need(offset == len(raw), "untouched clock")
    cells = []
    pairs = defaultdict(list)
    for (d, n, _, _, mode), observed in groups.items():
        pairs[mode].extend(contrast(observed, features[str(n)]))
    for device, receipt_id in enumerate(panel.ALL):
        build, widths = panel.plan(receipt_id)
        for n in widths:
            a, b = (ratios[device, n, arm] for arm in ("A", "AA"))
            need(len(a) == len(b) == (12 if build == 0 else 18), "arm size")
            ma, mb = median(a), median(b)
            cells.append(
                {
                    "device_index": device,
                    "n": n,
                    "series": len(a),
                    "A": round(ma * 10**6),
                    "AA": round(mb * 10**6),
                    "both": min(ma, mb) >= LIMIT,
                    "single_series_above": [sum(v >= LIMIT for v in x) for x in (a, b)],
                }
            )
    table = {}
    for name, length in (("primary", 18), ("older", 12), ("all", None)):
        split = [r for r in cells if length is None or r["series"] == length]
        table[name] = {
            "all": summary(split),
            "110": summary([r for r in split if r["n"] == 110]),
        }
    need(
        table["primary"]["all"]["cells"] == 71
        and table["older"]["all"]["cells"] == 30
        and 3 * table["all"]["all"]["series_per_arm"] == receipt["series"],
        "coverage",
    )
    return {
        "fixture": features,
        "by_cell": cells,
        "stock": table,
        "B_by_mode": {
            m: {"series": len(v), "early_ppm": round(median(v) * 10**6)}
            for m, v in modes.items()
        },
        "comparisons": census([c for v in pairs.values() for c in v]),
        "by_mode": {k: census(v) for k, v in pairs.items()},
        "aligned": sha(encode(receipt)),
        "serving": False,
        "causal": False,
        "same_as_v77": False,
    }
