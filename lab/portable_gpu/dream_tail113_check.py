"""Reconcile disjoint wall intervals and separate thread charges on the CPU excerpt."""

from collections import Counter
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_expert112_check as pair
from .dream_match import need

CASES = [[11311, 2, 55], [11317, 2, 47], [11321, 2, 59], [11327, 2, 64], [11329, 2, 43]]
MODES = {
    "stock": (0,),
    "checked": (1,),
    "overhead": (5,) * 6,
    "profile": (5, 3, 5, 3, 5, 5),
}
FLAGS = (False, True, False, True, False, False)
SAN = "0965a2f63df887e962d40866c72338b7ced88627a457cea99629e146e4cf9fef"
RELEASE = "3b5089ab4936b20cc965d42b9cc941c2992caca35cb933be5f667cf9ffd70ea3"
GROUPS = ("head", "down", "dense", "pruned", "other", "between", "sixth_exit")
ORDER = ((0, 1, 2), (4, 3, 5))


def kind(meta, n):
    op, dtype, k, m, width, tokens, _index, fused, nth = meta
    need(
        type(op) is str
        and type(dtype) is str
        and all(type(x) is int and x >= 0 for x in meta[2:])
        and nth == 2,
        "metadata",
    )
    if op == "MUL_MAT_ID":
        need(
            dtype in ("q4_K", "q5_K")
            and tokens in (n, 2)
            and width == 8
            and fused == 0,
            "routed extent",
        )
        if dtype == "q4_K":
            need((k, m) == (2048, 512), "gate")
            return "full" if tokens == n else "pruned"
        need((k, m) == (512, 2048), "expert output")
        return "down"
    if op == "MUL_MAT" and dtype == "q6_K":
        need((k, m, width, tokens, fused) == (2048, 248320, 2, 1, 0), "output type")
        return "head"
    if op == "MUL_MAT" and dtype == "q8_0":
        return "dense"
    return "other"


def check_clock(t, prev, end):
    need(len(t) == 9 and all(type(v) is int and v > 0 for v in t), "stamp")
    wall = t[::3]
    need(
        prev <= wall[0] <= t[2] <= wall[1] <= t[5] <= wall[2] <= t[8] <= end
        and t[1] <= t[4] <= t[7],
        "bad timeline",
    )


def analyse(row):
    pair.measure(row)
    data = row["graph"]
    need(len(data) == 227, "node census")
    left, right = row["window"]
    n = row["case"][2] * 2
    cursor = left
    latest = [left, left]
    classes = []
    counts = Counter()
    bins = Counter({k: 0 for k in GROUPS})
    charges = {k: [0, 0] for k in GROUPS}
    worker = []
    shapes = Counter()
    cut = None
    before = None
    full = []
    after_cpu = [0, 0]
    barrier = [0, 0]
    crossing = [0, 0]
    brackets = [0, 0]
    index = -1
    for meta, a, b in data:
        tag = kind(meta, n)
        need(meta[6] > index, "out of order node")
        index = meta[6] + meta[7]
        for j, t in enumerate((a, b)):
            check_clock(t, latest[j], right)
            latest[j] = t[8]
            brackets[j] += sum(t[i + 2] - t[i] for i in (0, 3, 6))
        lo = min(a[2], b[2])
        hi = max(a[3], b[3])
        need(cursor <= lo <= hi, "overlapping computation")
        if tag in ("full", "pruned", "down", "head"):
            classes.append(tag)
        if tag == "full":
            node = len(full)
            need(node < 6 and cut is None, "extra full projection")
            records = row["ops"][node]
            for t, events in zip((a, b), records, strict=True):
                need(
                    t[2] <= events[0][1] and events[-1][3] <= t[3],
                    "marker outside projection",
                )
            first = min(w[0][2] for w in records)
            finish = max(w[-1][3] for w in records)
            full.append(finish - first)
            if before is None:
                before = first - left
            if node == 5:
                cut = finish
                bins["sixth_exit"] = hi - cut
        elif cut is not None:
            bins["between"] += lo - cursor
            bins[tag] += hi - lo
            counts[tag] += 1
            if tag in ("head", "down", "dense"):
                shapes["/".join(map(str, meta[:6]))] += hi - lo
            for j, t in enumerate((a, b)):
                charge = t[4] - t[1]
                charges[tag][j] += charge
                after_cpu[j] += charge
                barrier[j] += t[7] - t[4]
                crossing[j] += t[6] - t[5]
        cursor = hi
    need(
        classes == ["full", "full", "down"] * 3 + ["pruned", "pruned", "down", "head"],
        "expert order",
    )
    need(
        [m[5] for m, _, _ in data if m[:2] == ["MUL_MAT_ID", "q5_K"]] == [n, n, n, 2],
        "down extent",
    )
    bins["between"] += right - cursor
    need(
        cut is not None and bins.total() == right - cut and min(bins.values()) >= 0,
        "wrong tail",
    )
    for j in (0, 1):
        worker.append(
            {
                "node_cpu_ns": after_cpu[j],
                "boundary_cpu_ns": barrier[j],
                "boundary_wall_ns": crossing[j],
                "stamp_span_ns": brackets[j],
            }
        )
    return {
        "case": row["case"],
        "mode": row["mode"],
        "prefill_ns": right - left,
        "before_ns": before,
        "matrix_ns": sum(full),
        "intermediate_ns": cut - left - before - sum(full),
        "tail_ns": bins.total(),
        "wall_ns": dict(bins),
        "threads": worker,
        "charge_ns": charges,
        "shapes": dict(shapes),
        "counts": dict(counts),
        "sequence": sha(encode([x[0] for x in data])),
    }


def validate(doc, stage, identity, stock=None):
    binary = {
        "stock": pair.op.base.STOCK,
        "checked": SAN,
        "profile": RELEASE,
        "overhead": RELEASE,
    }[stage]
    pair.op.base.panel(doc, stage, identity, binary, CASES, MODES[stage], stock)
    last = 0
    hashes = {}
    reports = []
    for i, r in enumerate(doc["records"]):
        pair.measure(r)
        active = stage in ("profile", "checked") or (
            stage == "overhead" and FLAGS[i % 6]
        )
        need(
            (active and r["graph"]) or (not active and r["graph"] == []),
            "wrong observation",
        )
        need(last < r["run"][0], "overlapping runs")
        last = r["run"][1]
        if active:
            summary = analyse(r)
            need(
                hashes.setdefault(r["case"][0], summary["sequence"])
                == summary["sequence"],
                "changed sequence",
            )
            reports.append(summary)
    return reports


def assess(panels, identity):
    valid = {
        s: validate(panels[s], s, identity, None if s == "stock" else panels["stock"])
        for s in MODES
    }
    stamps = {r["case"][0]: r["sequence"] for r in valid["checked"]}
    need(
        all(
            r["sequence"] == stamps[r["case"][0]]
            for rows in valid.values()
            for r in rows
        ),
        "sequence mismatch",
    )
    rows = valid["profile"]
    outcomes = []
    overhead = []
    for start in range(0, len(rows), 6):
        for direction, order in enumerate(ORDER):
            indices = [start + j for j in order]
            triple = [rows[i] for i in indices]
            overhead.append(
                [
                    pair.measure(panels["overhead"]["records"][i])[0]["prefill"]
                    for i in indices
                ]
            )
            control = 2 if triple[2]["prefill_ns"] < triple[0]["prefill_ns"] else 0
            deltas = []
            for j in (0, 2):
                a, b = triple[j], triple[1]
                diff = {
                    k: b[k] - a[k]
                    for k in (
                        "before_ns",
                        "matrix_ns",
                        "intermediate_ns",
                        "tail_ns",
                        "prefill_ns",
                    )
                }
                diff["tail_parts"] = {
                    k: b["wall_ns"][k] - a["wall_ns"][k] for k in GROUPS
                }
                need(
                    sum(diff["tail_parts"].values()) == diff["tail_ns"]
                    and sum(
                        diff[k]
                        for k in (
                            "before_ns",
                            "matrix_ns",
                            "intermediate_ns",
                            "tail_ns",
                        )
                    )
                    == diff["prefill_ns"],
                    "lost time",
                )
                deltas.append(diff)
            metrics = [
                pair.measure(panels["profile"]["records"][i])[0] for i in indices
            ]
            lost = [
                k
                for k in pair.METRICS + pair.SLOTS
                if metrics[1][k] >= min(metrics[0][k], metrics[2][k])
            ]
            outcomes.append(
                {
                    "indices": indices,
                    "direction": direction,
                    "case": triple[1]["case"],
                    "lower": control,
                    "delta": deltas,
                    "missed": lost,
                }
            )
    treated = [rows[c["indices"][1]] for c in outcomes]
    keys = set(treated[0]["shapes"])
    # Prompt extent is a variable axis. Compare families, not a held-out length.
    need(keys and all(r["tail_ns"] > 0 for r in treated), "empty tail")
    shares = {
        k: median(r["wall_ns"][k] / r["prefill_ns"] for r in treated) for k in GROUPS
    }
    leader = max(shares, key=shares.get)
    forecast = shares[leader] / 2
    positive = sum(not x["missed"] for x in outcomes)
    return {
        "rows": rows,
        "contrasts": outcomes,
        "observer_ns": overhead,
        "shares": shares,
        "largest": leader,
        "halve_fraction": forecast,
        "strict_pairs": positive,
        "next": "isolate_" + leader if leader in ("dense", "head", "down") else "pause",
        "cause_confirmed": False,
        "service_gain": None,
        "adopt": False,
    }
