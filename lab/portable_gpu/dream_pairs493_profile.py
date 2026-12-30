"""Transfer only invariant per-width replay counts, never time or speed."""

from collections import Counter

from ironmule import expert_table, expert_tiles
from ironmule._experience_store import encode, sha

from .dream_match import need

SAME = ("outputs", "global_output", "mma", "fp32_fma")
WORK = ("issued", "enabled")
FIELDS = {
    "global_input",
    "global_output",
    "shared_write",
    "shared_read",
    "front",
    "loop",
    "tail",
    "issued",
    "enabled",
    "lanes",
    "mma",
    "fp32_fma",
    "outputs",
}


def transfer(records):
    """Fail closed on a hidden address, data or origin dependence."""
    catalog = {}
    cover = Counter()
    for page, rows in records.items():
        need(page in ("parent", "single", "pair"), "unknown replay page")
        for r in rows:
            sample = r["sample"]
            width = sample["width"]
            mode = "parent" if page == "parent" else sample["mode"]
            need(
                type(width) is int
                and 0 <= width <= 16
                and (
                    page == "parent"
                    or mode == page
                    or (mode == "legacy" and page == "single")
                )
                and (
                    (page != "pair" and (page != "single" or width <= 8))
                    or (page == "pair" and width > 8)
                ),
                "unexpected replay shape",
            )
            shape = mode, width
            result = r["summary"]
            need(
                set(result) == FIELDS
                and all(type(v) is int and v >= 0 for v in result.values())
                and result["issued"]
                == result["front"] + result["loop"] + result["tail"]
                and result["outputs"] == 512 * width
                and result["global_output"] == 2048 * width,
                "missing summary",
            )
            payload = {k: r[k] for k in ("summary", "issues", "reduction", "enabled")}
            need(
                encode(catalog.setdefault(shape, payload)) == encode(payload),
                "not invariant by width",
            )
            cover[mode, width, sample["graph"] < 0] += 1
    for width in range(17):
        mate = ("pair" if width > 8 else "single", width)
        for key in (("parent", width), mate):
            need(
                cover[(*key, False)] >= 2 and cover[(*key, True)] >= 2, "missing domain"
            )
        if width <= 8:
            need(cover["legacy", width, True] >= 2, "untagged path missing")
        need(
            all(
                catalog[mate]["summary"][k] == catalog["parent", width]["summary"][k]
                for k in SAME
            ),
            "unequal requested work",
        )
        if width > 8:
            parent = catalog["parent", width]["summary"]
            need(
                all(
                    v
                    == catalog["parent", 8]["summary"][k]
                    + catalog["parent", width - 8]["summary"][k]
                    for k, v in parent.items()
                ),
                "incomplete parent decomposition",
            )
    return catalog


def delta(a, b):
    return {
        k: b.get(k, 0) - a.get(k, 0)
        for k in sorted(set(a) | set(b))
        if a.get(k, 0) != b.get(k, 0)
    }


def map_cost(histogram, catalog):
    counts = Counter()
    rows = expert_table.reference(histogram)
    for _, lo, hi, d in rows:
        if d <= 8:
            counts[8 + d if d > 0 else hi - lo] += 1
    groups = sum(n for w, n in counts.items() if w > 8)
    need(
        sum(counts.values()) + groups == len(rows)
        and sum(k * v for k, v in counts.items()) == 8 * expert_tiles.size(histogram),
        "incomplete map",
    )
    result = {
        "map": sha(encode(list(histogram))),
        "groups": groups,
        "widths": {str(k): v for k, v in counts.items()},
    }
    for arm in ("parent", "candidate"):
        tally = Counter()
        for w, n in counts.items():
            shape = (arm if arm == "parent" else "pair" if w > 8 else "single", w)
            for k, v in catalog[shape]["summary"].items():
                tally[k] += v * n
        result[arm] = dict(tally)
    need(
        all(result["parent"][k] == result["candidate"][k] for k in SAME),
        "unequal active work",
    )
    return result


def group(items):
    need(items, "missing inputs")
    a, b = Counter(), Counter()
    changes = {k: {"less": 0, "same": 0, "more": 0} for k in ("global_input", *WORK)}
    for item in items:
        p, q = item["parent"], item["candidate"]
        a.update(p)
        b.update(q)
        for k, r in changes.items():
            r["same" if q[k] == p[k] else "less" if q[k] < p[k] else "more"] += 1
    return {
        "maps": len(items),
        "paired": sum(v["groups"] for v in items),
        "parent": dict(a),
        "candidate": dict(b),
        "delta": delta(a, b),
        "outcomes": changes,
        "instruction_advantage": all(
            not changes[k]["more"] and changes[k]["less"] > 0 for k in WORK
        ),
        "rate": None,
        "device": False,
        "adopt": False,
    }


def compare(catalog):
    rows = []
    for width in range(17):
        base = catalog["parent", width]
        trial = catalog["single" if width <= 8 else "pair", width]
        diff = {k: delta(base[k], trial[k]) for k in base}
        need(
            sum(diff["issues"].values()) == diff["summary"].get("issued", 0)
            and sum(diff["reduction"].values()) == diff["summary"].get("loop", 0)
            and sum(diff["enabled"].values()) == diff["summary"].get("enabled", 0),
            "unaccounted instruction",
        )
        rows.append(
            {"width": width, "difference": diff, "parent": base, "trial": trial}
        )
    return rows
