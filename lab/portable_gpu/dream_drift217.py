"""Reconstruct paired worker charges on fixed inputs. Never correct a score."""

from collections import Counter
from itertools import accumulate

from ironmule._experience_store import encode, sha

from . import dream_ggml162 as clocks
from . import dream_packet216_memory as prior
from . import dream_stream172_memory as historical
from . import dream_worker160 as workers
from .dream_match import need

study = prior.analysis
STAGES = (*study.PHASES, "transfer")
ARCHIVES = {
    "replay172.txt": historical.PINS["blind.txt"],
    "receipts169.json": historical.PINS["receipts169.json"],
}


def pinned(raw, key):
    expected = (prior.INPUTS | prior.PINS | ARCHIVES).get(key)
    need(
        expected
        and key in raw
        and type(raw[key]) is bytes
        and sha(raw[key]) == expected,
        "foreign archive",
    )
    return raw[key]


def charges(stamps):
    """Intervals for inner worker CPU time given all reads of the same thread.

    At each bracket [l,r] for CPU reading c, wall-c is nondecreasing.
    Only the open space between brackets belongs to the inner window.
    The rest of the measurement is accounted for by its enclosing wall.
    """
    need(
        len(stamps) >= 2 and len(stamps) % 2 == 0 and clocks.clock_valid(stamps),
        "unresolved CPU trajectory",
    )
    lo = list(accumulate((a - c for a, c, _ in stamps), max))
    hi = list(accumulate((b - c for _, c, b in reversed(stamps)), min))[::-1]
    result = []
    for i in range(0, len(stamps), 2):
        width = stamps[i + 1][0] - stamps[i][2]
        upper = min(width, stamps[i + 1][1] - stamps[i][1])
        lower = max(0, width - hi[i + 1] + lo[i])
        need(width > 0 and 0 <= lower <= upper, "impossible charge")
        result.append([lower, upper])
    return result


def outline(raw, stage):
    """Revalidate only the three admitted CPU streams or the older transfer panel."""
    need(stage in STAGES, "excluded phase")
    if stage == "transfer":
        data = pinned(raw, "replay172.txt")
        info = prior.source.PARSE(pinned(raw, "receipts169.json"))["stages"]["blind"]
        start, end = info["start"], info["end"]
        old = historical.test
        need(
            start["schedule"] == old.schedule("blind").decode()
            and start["binary"] == old.IMAGES["native"]
            and end["stdout"] == sha(data)
            and end["stderr"] == sha(b"")
            and end["children"] == [0]
            and end["start"] == prior.digest(start),
            "unbound transfer",
        )
        parsed = historical.gate.parse(data, "blind")
        plan = []
        index = 0
        for i, (seed, n, d) in enumerate(old.CASES["blind"]):
            for arm, order, seq in old.triples(i, d):
                part = parsed[index : index + 6]
                need(
                    all(t["seed"] == seed and t["n"] == n for t in part),
                    "crossed operation",
                )
                plan.append((seed, 0, n, arm, order, seq, part))
                index += 6
        need(index == len(parsed), "transfer extent")
        return data, plan, (13, 22), 8

    data = pinned(raw, "direct-" + stage + ".txt")
    ranks = pinned(raw, "ranks201.bin")
    proof = pinned(raw, "source201.json")
    log = prior.source.PARSE(pinned(raw, "transport214.json"))["direct-" + stage]
    start, delivery, result = log["start"], log["delivery"], log["result"]
    monitor = log["status"].encode()
    prior.worker.validate(monitor, delivery["returncode"], delivery["children"])
    need(
        start["binary"] == prior.build.IMAGES["native"]
        and start["schedule"] == sha(prior.plan.schedule(ranks, proof, stage))
        and delivery["stdout"] == sha(data)
        and delivery["monitor"] == sha(monitor)
        and delivery["stderr"] == sha(b"")
        and result["start"] == prior.digest(start)
        and all(delivery[k] == result[k] for k in delivery),
        "unbound session",
    )
    parsed = study.gate.parse(data, stage, ranks, proof, direct=True)
    need(
        len(parsed) == result["cases"] == 18 and sha(encode(parsed)) == result["rows"],
        "different timings",
    )
    plan = []
    for g in parsed:
        for i, (arm, order, seq) in enumerate(prior.plan.triples(g["case"])):
            plan.append(
                (
                    g["case"] // 2,
                    g["slot"],
                    g["n"],
                    arm,
                    order,
                    seq,
                    g["rows"][6 * i : 6 * i + 6],
                )
            )
    return data, plan, (14, 26), 6


def series(raw, stage):
    data, plan, offsets, origin = outline(raw, stage)
    source = [list(map(int, l.split()[1:])) for l in data.splitlines()[:-1]]
    need(len(source) == len(plan) * 6, "partial schedule")
    limits = []
    for k in offsets:
        stamps = [line[j : j + 3] for line in source for j in (k, k + 3)]
        limits.append(charges(stamps))
    groups = []
    for j, (case, slot, n, treatment, order, seq, part) in enumerate(plan):
        need(
            len(part) == 6
            and "".join(v["arm"] for v in part) == "".join(s * 2 for s in seq)
            and seq == (("A" + seq[1] + "A") if not order else (seq[0] + "AA")),
            "foreign order",
        )
        rows = []
        for i, rec in enumerate(part):
            pos = j * 6 + i
            line = source[pos]
            begin, end = line[origin : origin + 2]
            spans = [(line[k + 2], line[k + 3]) for k in offsets]
            charge = [v[pos] for v in limits]
            for bounds, w in zip(charge, rec["workers"], strict=True):
                need(
                    w["charge"] is not None
                    and w["charge"][0] <= bounds[0] <= bounds[1] <= w["charge"][1],
                    "inconsistent lane",
                )
            counts = workers.partition(*spans)
            need(
                sum(counts.values()) == rec["wall"]
                and rec["before"] + sum(counts.values()) + rec["after"]
                == end - begin
                == rec["parallel"],
                "overlap",
            )
            rows.append(
                {
                    "mode": rec["arm"],
                    "begin": begin,
                    "outer": end - begin,
                    "before": rec["before"],
                    "after": rec["after"],
                    "parts": counts,
                    "cpu": charge,
                    "windows": spans,
                }
            )
        groups.append(
            {
                "case": case,
                "slot": slot,
                "n": n,
                "arm": treatment,
                "order": order,
                "rows": rows,
            }
        )
    return groups


def change(a, b):
    """Necessary conditions only. Bounds from different timestamps may depend."""
    delta = []
    residual = []
    for i, (first, last) in enumerate(zip(a["cpu"], b["cpu"], strict=True)):
        lo, hi = last[0] - first[1], last[1] - first[0]
        delta.append([lo, hi])
        start, stop = a["windows"][i]
        x, y = b["windows"][i]
        residual.append([y - x - stop + start - hi, y - x - stop + start - lo])
    rising = sum(d[0] > 0 for d in delta)
    flat = sum(d[1] <= 0 for d in delta)
    kind = (
        "both"
        if rising == 2
        else "neither"
        if flat == 2
        else "one"
        if rising == flat == 1
        else "unknown"
    )
    # Disjoint intervals for the two multiplicative changes rule out a
    # single common scale. Their intersection cannot establish a cause.
    (a0, a1), (b0, b1) = a["cpu"], b["cpu"]
    scale = None
    if min(a0[0], a1[0]) > 0:
        scale = b0[0] * a1[0] > b1[1] * a0[1] or b1[0] * a0[0] > b0[1] * a1[1]
    aligned = [max(b0[k], b1[k]) - max(a0[1 - k], a1[1 - k]) for k in (0, 1)]
    outer = b["outer"] - a["outer"]
    components = {k: b["parts"][k] - v for k, v in a["parts"].items()}
    components.update({k: b[k] - a[k] for k in ("before", "after")})
    need(sum(components.values()) == outer, "wall partition drift")
    return {
        "outer": outer,
        "parts": components,
        "cpu": delta,
        "uncharged": residual,
        "aligned": aligned,
        "rising": kind,
        "scale_excluded": scale,
    }


def effects(block):
    rows = block["rows"]
    warm = [change(rows[k], rows[k + 1]) for k in (0, 2, 4)]
    first, trial = (3, 1) if block["order"] else (1, 3)
    comparisons = [change(rows[k], rows[trial]) for k in (first, 5)]
    return {
        **{k: v for k, v in block.items() if k != "rows"},
        "warm": warm,
        "control": change(rows[first], rows[5]),
        "trial": comparisons,
    }


def stats(items):
    counts = Counter(c["rising"] for c in items)
    return {
        "count": len(items),
        "rise": {k: counts[k] for k in ("both", "one", "neither", "unknown")},
        "scale_excluded": sum(c["scale_excluded"] is True for c in items),
        "aligned_increase": sum(c["aligned"][0] > 0 for c in items),
        "outer_increase": sum(c["outer"] > 0 for c in items),
    }


def summarize(data):
    all_items = [t for stage in study.PHASES for t in data[stage]]
    held = data["right"] + data["blind"]
    detail = {}
    for n in (110, 52, 298):
        rows = [t for t in held if t["arm"] == "B" and t["n"] == n]
        losses = [[c for c in t["trial"] if c["outer"] >= 0] for t in rows]
        failed = [group for group in losses if group]
        detail[str(n)] = {
            "triples": len(rows),
            "failed": len(failed),
            "losses": stats([c for group in failed for c in group]),
            "only_one_lane_on_all": sum(
                all(c["rising"] == "one" for c in group) for group in failed
            ),
            "both_on_at_least_one": sum(
                any(c["rising"] == "both" for c in group) for group in failed
            ),
            "controls": stats([t["control"] for t in rows]),
            "same_B": stats([t["warm"][1 - t["order"]] for t in rows]),
        }
    return {
        "all_pairs": stats([c for t in all_items for c in t["warm"]]),
        "held_B": detail,
        "triples": len(all_items),
        "unchanged_scores": True,
    }
