"""Join the original ID producer to the new standalone projection once.

Project instruction and byte counts onto immutable ID histograms. Preserve
separate reader-only, producer-only, and combined amounts, never a service
forecast. Keep the two distinct untagged and paired baselines.
"""

from collections import Counter

from ironmule import expert_table, expert_tiles
from ironmule._experience_store import encode, sha

from . import dream_lanes511_total as both
from .dream_match import need

cross = both.cross
profile = cross.profile
SUBSETS = ("primary", "original", "repetitions", "all", "distinct", "ordered")
DIGEST = "6044810bbd2ae770dfb69c5708a39d73067b7bbe9b927be61dd0e0ff09bd6570"


def catalogue(rows, archive):
    need(len(rows) == 102 and len(archive) == 17, "incomplete parent ages")
    evidence = Counter()
    shapes = {}
    for row in rows:
        sample = row["sample"]
        w = sample["width"]
        real = sample["graph"] >= 0
        need(
            type(w) is int
            and 0 <= w <= 16
            and sample["mode"] == ("pair" if w > 8 else "single"),
            "foreign width",
        )
        evidence[w, real] += 1
        e = {k: row[k] for k in ("summary", "issues", "enabled", "reduction")}
        need(encode(e) == encode(shapes.setdefault(w, e)), "data-dependent counts")
    changes = []
    for w in range(17):
        need(
            (evidence[w, True], evidence[w, False]) == (4, 2)
            and archive[w]["width"] == w,
            "missing occupancy",
        )
        before = archive[w]["parent"]
        after = shapes[w]
        for group in (before, after):
            count = group["summary"]
            need(
                set(count) == profile.FIELDS
                and all(type(v) is int and v >= 0 for v in count.values())
                and count["issued"] == count["front"] + count["loop"] + count["tail"]
                and count["outputs"] == 512 * w
                and count["global_output"] == 2048 * w,
                "wrong shape",
            )
        n = (w + 7) // 8
        delta = cross.change(before, after, 17 * 8 * 4 * 8 * n)
        need(
            delta["summary"].get("front", 0) == -320 * n
            and delta["summary"].get("tail", 0) == 0
            and all(
                delta["summary"].get(k, 0) == -4672 * n for k in ("issued", "enabled")
            ),
            "unaccounted physical instructions",
        )
        if w > 8:
            need(
                all(
                    v == shapes[8]["summary"][k] + shapes[w - 8]["summary"][k]
                    for k, v in after["summary"].items()
                ),
                "incorrect split",
            )
        changes.append(delta)
    return [shapes[i] for i in range(17)], changes


def consume(histogram, shapes):
    rows = expert_table.reference(histogram)
    demand = Counter(hi - lo for _, lo, hi, _ in rows)
    need(
        sum(w * n for w, n in demand.items()) == 8 * expert_tiles.size(histogram)
        and all(0 <= w <= 8 for w in demand),
        "bad ID table",
    )
    return {
        k: sum(shapes[w]["summary"][k] * n for w, n in demand.items())
        for k in profile.FIELDS
    }


def project(proof, old, producer, receipt, workloads):
    need(
        sha(encode(proof) + b"\n") == DIGEST
        and not proof["grant"]
        and not proof["device"],
        "unbound reader",
    )
    need(
        sha(encode(old) + b"\n")
        == "f4a090203c3e1ed54b35c46672192030b32e4366081e1b1f6fa3bcf745b2c25c"
        and sha(encode(producer) + b"\n")
        == "d8187bb1a0737060ca54400bc2d2bad1e9e71f72b646d54c6258abc311d17869"
        and sha(encode(receipt) + b"\n")
        == "027b3206ff6baaa31a70ce4b2381fcb36f5c21f1ba836971a84d141f50fd43c1",
        "foreign controls",
    )
    shapes, deltas = catalogue(proof["rows"], old["widths"])
    bound, report = both.replay(old, producer["responses"])
    need(report == receipt and len(workloads) == len(bound) == 87, "wrong cohort")
    originals = [v["parent"] for v in old["widths"]]
    result = []
    histograms = {}
    inputs = {}
    for item, row, case in zip(workloads, bound, old["pairs"], strict=True):
        expected = consume(item, originals)
        new = consume(item, shapes)
        need(
            sha(encode(list(item))) == row["map"] == case["map"]
            and expected == case["axes"]["single"]
            and all(expected[k] == new[k] for k in cross.TRAFFIC),
            "changed routing or traffic",
        )
        current = {k: dict(row[k]) for k in ("producer", "consumer", "total")}
        first = current["producer"]["single"]
        current["producer"]["lifted"] = first
        current["consumer"]["lifted"] = {k: new[k] for k in both.FIELDS}
        current["total"]["lifted"] = {k: new[k] + first[k] for k in both.FIELDS}
        joined = {**row, **current}
        need(
            histograms.setdefault(row["map"], joined)["consumer"] == current["consumer"]
            and inputs.setdefault(row["ids"], joined) == joined,
            "aliased workload",
        )
        result.append(joined)
    parts = (
        result[:9],
        result[:66],
        result[66:],
        result,
        list(histograms.values()),
        list(inputs.values()),
    )
    need(tuple(map(len, parts)) == (9, 66, 21, 87, 78, 84), "scope drift")
    comparisons = {}
    for origin in both.ORDER:
        panels = {}
        for name, subset in zip(SUBSETS, parts, strict=True):
            panels[name] = {
                part: profile.group(
                    [
                        {
                            "parent": r[part][origin],
                            "candidate": r[part]["lifted"],
                            "groups": r["groups"],
                        }
                        for r in subset
                    ]
                )
                for part in ("producer", "consumer", "total")
            }
        comparisons[origin] = panels
    return {
        "changes": deltas,
        "widths": shapes,
        "maps": sha(encode(result)),
        "comparisons": comparisons,
        "device": False,
        "service": False,
        "g2": False,
        "seconds": None,
        "ttft": None,
        "throughput": None,
        "grant": False,
    }
