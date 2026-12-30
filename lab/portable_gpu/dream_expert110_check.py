"""Reconcile both worker timelines against a complete, unmodified reference."""

from collections import Counter
from itertools import pairwise

from ironmule._experience_store import DIGEST, encode

from .dream_match import need

CASES = [[11037, 2, 55], [11041, 2, 49], [11043, 2, 61]]
STOCK = "639ca2fdabdfa57088a4bd0f3cd23f1ad1e2be864142ae53c979b7b4a2bda72a"


def number(value):
    need(type(value) is int and value > 0, "invalid clock")
    return value


def split(workers):
    need(type(workers) is list and len(workers) == 2, "worker count")
    for w in workers:
        need(
            len(w) == 5
            and all(number(t) for t in w)
            and w == sorted(w)
            and w[3] < w[4],
            "broken phase",
        )
    a, b = workers
    need(max(a[2], b[2]) <= min(a[3], b[3]), "early barrier exit")
    start = min(a[0], b[0])
    stop = max(a[4], b[4])
    times = sorted(set(a + b))
    parts = Counter()
    for lo, hi in pairwise(times):
        status = []
        for w in workers:
            for i, phase in enumerate(("quant", "route", "barrier", "dot")):
                if w[i] <= lo < w[i + 1]:
                    status.append(phase)
        if "dot" in status:
            name = (
                "dual"
                if status.count("dot") == 2
                else "dot_barrier"
                if "barrier" in status
                else "single"
            )
        elif "route" in status:
            name = "quant_route" if "quant" in status else "route"
        elif "quant" in status:
            name = "quant"
        else:
            need("barrier" in status, "uncovered time")
            name = "barrier"
        parts[name] += hi - lo
    need(sum(parts.values()) == stop - start, "overlap")
    return start, stop, parts


def widths(values, n):
    need(
        values
        and all(
            len(r) == 2 and type(r[0]) is int and 0 <= r[0] <= n and number(r[1])
            for r in values
        ),
        "invalid width",
    )
    need(
        sorted(dict(values).items()) == list(map(tuple, values))
        and sum(v for _, v in values) == 256
        and sum(k * v for k, v in values) == 8 * n,
        "routing mismatch",
    )
    return Counter(dict(values))


def trace(row):
    start, end = row["window"]
    need(len(row["ops"]) == 8 and number(start) < number(end), "partial pair")
    prev = start
    full = Counter()
    pruned = Counter()
    hist = Counter()
    for i, op in enumerate(row["ops"]):
        left, right, parts = split(op["workers"])
        need(prev <= left < right <= end, "overlapping calls")
        prev = right
        if i < 6:
            full.update(parts)
            hist.update(widths(op["widths"], 2 * row["case"][2]))
        else:
            pruned.update(parts)
            widths(op["widths"], 2)
    span = end - start
    active = sum(full[k] for k in ("dual", "single", "dot_barrier"))
    other = span - full.total() - pruned.total()
    need(other > 0 and full.total() >= active > 0, "wrong coverage")
    work = sum(n * count for n, count in hist.items())
    pairs = sum((n // 2) * 2 * count for n, count in hist.items())
    return {
        "case": row["case"],
        "span_ns": span,
        "full_ns": dict(full),
        "tail_ns": dict(pruned),
        "other_ns": other,
        "matrix_ns": active,
        "matrix_share": active / span,
        "if_matrix_twice_as_fast": active / (2 * span),
        "widths": [[n, v] for n, v in sorted(hist.items())],
        "routed": work,
        "paired": pairs,
        "eligible": 2 * pairs > work and 2 * active > full.total(),
    }


def panel(doc, stage, identity, binary, cases, modes, control=None):
    need(
        doc["stage"] == stage and number(doc["rss_kib"]) <= 12 * 1024 * 1024,
        "panel resource",
    )
    need(
        identity["gpu"] is False
        and identity["affinity"] == [0, 1]
        and identity["threads"] == 2
        and DIGEST.fullmatch(binary)
        and encode(doc["identity"])
        == encode(
            {**identity, "native": {**identity["native"], "libggml-cpu": binary}}
        ),
        "foreign machine",
    )
    if stage == "stock":
        need(control is None and modes == (0,) and binary == STOCK, "bad stock")
    else:
        need(type(control) is dict, "missing baseline")
        panel(control, "stock", identity, STOCK, cases, (0,))
    plan = [(i, m) for i in range(len(cases)) for m in modes]
    need(len(doc["records"]) == len(plan), "missing records")
    prompts = set()
    last = 0
    for (i, mode), row in zip(plan, doc["records"], strict=True):
        need(
            encode(row["case"]) == encode(cases[i])
            and type(row["mode"]) is int
            and row["mode"] == mode,
            "order",
        )
        begin, end = row["window"]
        need(
            last < number(begin) < number(end) and end - begin < 120_000_000_000,
            "clock outside",
        )
        last = end
        need(
            len(row["inputs"]) == 2
            and all(
                number(x["length"]) == cases[i][2] and DIGEST.fullmatch(x["prompt"])
                for x in row["inputs"]
            ),
            "pair length",
        )
        prompts.update(x["prompt"] for x in row["inputs"])
        need(
            all(DIGEST.fullmatch(row[key]) for key in ("events", "tokens", "logits")),
            "incomplete output",
        )
        if control is None:
            need(row["ops"] == [], "instrumented control")
        else:
            ref = control["records"][i]
            need(
                all(
                    encode(row[k]) == encode(ref[k])
                    for k in ("events", "tokens", "logits", "inputs")
                ),
                "reference mismatch",
            )
    need(len(prompts) == 2 * len(cases), "repeated prompts")


def assess(data):
    panel(
        data["routed"],
        "trace",
        data["stock"]["identity"],
        data["split"]["binary"],
        CASES,
        (1,),
        data["reference"],
    )
    rows = [trace(x) for x in data["routed"]["records"]]
    return {
        "cases": rows,
        "next": "share_expert_unpack" if all(r["eligible"] for r in rows) else "pause",
        "gain": None,
        "cause_confirmed": False,
        "service_transfer": None,
        "adopt": False,
    }
