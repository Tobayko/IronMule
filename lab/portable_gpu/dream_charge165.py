"""Partial identification of charged worker time with a changing critical lane."""

from itertools import accumulate, pairwise

from ironmule._experience_store import encode, sha

from . import dream_ggml162 as trace
from . import dream_ggml163 as study
from .dream_match import need

TRIAL = "6cdae2f1c96a45c8b49d9995e0bf79aed8b479091f3556d92934a550b3ba0eab"
PROOF = "94d6546447b646c910735ae5eea3c81e98c839798cac923696ac0cf6c0799d44"


def constraints(lane):
    """u = wall instant of thread-clock read minus its CPU value is monotone.

    Each CPU reading has a wall bracket. Tighten earlier upper bounds
    backwards and later lower bounds forwards on the whole thread.
    """
    stamps = []
    pairs = []
    for op in lane:
        base = len(stamps)
        stamps.extend(op["samples"])
        if "start" not in op:
            continue
        i = base + 4
        start, stop = op["start"], op["stop"]
        need(
            type(start) is type(stop) is int
            and len(op["samples"]) == 7
            and stamps[i][2] <= start < stop <= stamps[i + 1][0],
            "evaluation outside brackets",
        )
        pairs.append((i, start, stop))
    need(pairs and trace.clock_valid(stamps), "infeasible worker clock")
    lo = list(accumulate((l - c for l, c, r in stamps), max))
    hi = list(accumulate((r - c for l, c, r in reversed(stamps)), min))[::-1]
    result = []
    for i, a, b in pairs:
        # Fixed CPU charge x inside [a,b] requires u[i+1]-u[i] >= b-a-x.
        # The remaining charge fits into the two outer parts of the bracket.
        least = max(0, b - a - (hi[i + 1] - lo[i]))
        most = min(b - a, stamps[i + 1][1] - stamps[i][1])
        need(0 <= least <= most, "empty charge interval")
        result.append([least, most])
    return {"lo": lo, "hi": hi, "pairs": pairs, "cpu": result}


def compatible(data, charges):
    """Check all six candidate charges simultaneously, including intervening reads."""
    need(len(charges) == len(data["pairs"]), "incomplete targets")
    steps = {}
    for (i, a, b), (lo, hi), x in zip(data["pairs"], data["cpu"], charges, strict=True):
        if type(x) is not int or not lo <= x <= hi:
            return False
        steps[i + 1] = b - a - x
    current = data["lo"][0]
    for i, (l, r) in enumerate(zip(data["lo"], data["hi"], strict=True)):
        current = max(l, current + steps.get(i, 0))
        if current > r:
            return False
    return True


def common(series):
    """Equality feasibility. Any smaller target tightens a lower bound."""
    need(len(series) >= 2, "missing comparison")
    targets = [
        min(v[1] for v in group)
        for group in zip(*(s["cpu"] for s in series), strict=True)
    ]
    return all(compatible(s, targets) for s in series)


def sums(values):
    return [sum(col) for col in zip(*values, strict=True)]


def envelope(lanes, skew):
    need(len(lanes) == 2 and type(skew) is bool, "worker count")
    result = []
    required = [[], []]
    for j, (a, b) in enumerate(zip(*(x["pairs"] for x in lanes), strict=True)):
        start = min(a[1], b[1])
        width = max(a[2], b[2]) - start
        offsets = [x[1] - start if skew else 0 for x in (a, b)]
        cpu = [x["cpu"][j] for x in lanes]
        limits = [
            max(o + v[k] for o, v in zip(offsets, cpu, strict=True)) for k in (0, 1)
        ]
        for i in (0, 1):
            required[i].append(min(cpu[i][1], limits[0] - offsets[i]))
        need(0 <= limits[0] <= limits[1] <= width, "invalid envelope")
        result.append(
            {
                "wall": width,
                "charge_path": limits,
                "unexplained": [width - limits[1], width - limits[0]],
            }
        )
    return {
        "nodes": result,
        "path": sums([v["charge_path"] for v in result]),
        "lower_attainable": all(
            compatible(d, x) for d, x in zip(lanes, required, strict=True)
        ),
        "upper_attainable": all(compatible(d, [v[1] for v in d["cpu"]]) for d in lanes),
    }


def profile(row):
    """Wall and thread time stay distinct. Never add simultaneous worker clocks to wall time."""
    need(len(row["data"]) == 2 and all(len(w) == 8 for w in row["data"]), "wrong graph")
    lanes = [constraints(w) for w in row["data"]]
    need(all(len(x["pairs"]) == 6 for x in lanes), "missing full-width node")
    for d in lanes:
        need(all(p[2] <= q[1] for p, q in pairwise(d["pairs"])), "repeated operation")
    original = envelope(lanes, True)
    aligned = envelope(lanes, False)
    wall = sum(v["wall"] for v in original["nodes"])
    need(wall == trace.detail(row)["wall"]["evaluate"], "different evaluation clock")
    return {
        "ticket": row["ticket"],
        "wall": wall,
        "worker_ns": [sums(d["cpu"]) for d in lanes],
        "per_node": [d["cpu"] for d in lanes],
        "observed_starts": original,
        "aligned_starts": aligned,
    }, lanes


def difference(b, a):
    return [b[0] - a[1], b[1] - a[0]]


def audit(data, receipt):
    need(
        sha(data) == TRIAL
        and sha(receipt) == PROOF
        and encode(study.audit(data)) + b"\n" == receipt,
        "unbound graph",
    )
    rows = [r for r in trace.parse(data, "ablation") if 1 <= r["trial"] <= 6]
    proofs = []
    results = []
    for seed, n in trace.FRESH:
        g = [row for row in rows if row["seed"] == seed]
        need([r["kind"] for r in g] == [2, 3, 2, 3, 2, 2], "trial order")
        details = [profile(r) for r in g]
        proofs.extend(d[0] for d in details)
        for order, slots in zip(
            ("A-B-AA", "B-A-AA"), ((0, 1, 2), (4, 3, 5)), strict=True
        ):
            triple = [details[i] for i in slots]

            def check(group):
                return [common([x[1][i] for x in group]) for i in (0, 1)]

            def delta(b, a):
                return {
                    "wall": b["wall"] - a["wall"],
                    "worker_ns": [
                        difference(y, x)
                        for y, x in zip(b["worker_ns"], a["worker_ns"], strict=True)
                    ],
                    **{
                        k: difference(b[k]["path"], a[k]["path"])
                        for k in ("observed_starts", "aligned_starts")
                    },
                }

            a, b, c = [x[0] for x in triple]
            results.append(
                {
                    "seed": seed,
                    "width": n,
                    "order": order,
                    "same_charge_feasible": check(triple),
                    "controls_feasible": check([triple[0], triple[2]]),
                    "b_a": delta(b, a),
                    "b_aa": delta(b, c),
                    "aa_a": delta(c, a),
                }
            )
    need(len(results) == 6 and len(proofs) == 18, "partial panel")
    return {
        "profiles": proofs,
        "comparisons": results,
        "equal_controls_possible": sum(all(r["controls_feasible"]) for r in results),
        "equal_triples_possible": sum(all(r["same_charge_feasible"]) for r in results),
        "all_bounds_attained": all(
            z[k][a + "_attainable"]
            for z in proofs
            for k in ("observed_starts", "aligned_starts")
            for a in ("lower", "upper")
        ),
        "cause_confirmed": False,
        "training_labels": 0,
        "device_transfer": False,
        "adoption": False,
        "next": "pause",
    }
