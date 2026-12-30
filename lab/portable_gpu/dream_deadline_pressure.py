"""Attribute a missed deadline to necessary work on the engine path.

Every calculation holds the remaining clocks fixed. Node types from
another run may guide an experiment but never become time in this run.
No qualification, parameter update, or code execution occurs here.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from statistics import median

from . import dream_dense_residual as dense
from .dream_match import need

study = dense.study
same = dense.same
UNIT = dense.UNIT


def budget(sample, trial):
    """Eligible, disjoint *native* work. Don't subtract Python, validation or the prior change."""
    wave = sample["wave"]
    start, stop = wave["run"]
    dense_total, by_slot = dense.exposure(sample)
    same(dense_total, trial["candidate_clock"]["dense"])
    spans = []
    cursor = start
    for j, c in enumerate(wave["calls"]):
        a, b = c["window"][:2]
        need(
            cursor <= a < b <= stop and c["prefill"] == (j < len(wave["calls"]) - 1),
            "invalid native region",
        )
        cursor = b
        if c["prefill"]:
            ledgers = sample["dense"][j]["ledger"]
            for idx in range(4):
                need(
                    all(
                        a <= ledgers[v][0] < ledgers[v][3] <= b for v in (idx, idx + 4)
                    ),
                    "escaped dense span",
                )
            spans.append((a, b))
        else:
            need(
                max(wave["first"]) <= a < b <= min(wave["finish"]),
                "decode before first token",
            )
            decode = b - a
    prefill = sum(b - a for a, b in spans) - dense_total
    need(
        0 < prefill < trial["elapsed"]["prefill"][1]
        and 0 < decode <= trial["elapsed"]["decode"][1],
        "invalid residual scope",
    )
    exposed = []
    for i, t in enumerate(wave["first"]):
        need(
            start < t <= stop and not any(a < t < b for a, b in spans),
            "incomplete prefill",
        )
        value = sum(b - a for a, b in spans if b <= t) - by_slot["first"][i]
        need(
            0 < value <= prefill and t - start == trial["elapsed"][f"first{i}"][1],
            "foreign request clock",
        )
        exposed.append(value)
    need(
        max(exposed) == prefill
        and prefill + decode + dense_total
        < stop - start
        == trial["elapsed"]["wall"][1],
        "bad delivery partition",
    )
    return {
        "remaining_prefill_ns": prefill,
        "by_first_ns": exposed,
        "decode_ns": decode,
    }


def deficits(times, scope, p, d):
    """Recompute every slot and order statistic. A tie is a failure even at one ppm."""
    need(all(type(v) is int and 0 <= v <= UNIT for v in (p, d)), "invalid sensitivity")
    pre = scope["remaining_prefill_ns"] * p
    both = pre + scope["decode_ns"] * d
    scales = scope["by_first_ns"]
    v = {
        "wall": times["wall"][1] * UNIT - both,
        "prefill": times["prefill"][1] * UNIT - pre,
    }
    for event, name in (("first", "ttft"), ("finish", "latency")):
        values = []
        for i, available in enumerate(scales):
            key = event + str(i)
            val = times[key][1] * UNIT - (available * p if event == "first" else both)
            values.append(val)
            v[key] = val
        v[event] = max(values)
        v[name + "_p95"] = study.paired.quantile(values)
        v[name + "_median"] = median([Fraction(t) for t in values])
    need(min(v.values()) > 0, "overstated sensitivity")
    return sorted(k for k, t in v.items() if t >= Fraction(min(times[k][::2])) * UNIT)


def crossing(test):
    """First sufficient integer reduction, or no solution within observed work."""
    if not test(0):
        return 0
    if test(UNIT):
        return None
    low, high = 0, UNIT
    while low + 1 < high:
        center = (low + high) // 2
        if test(center):
            low = center
        else:
            high = center
    need(test(high - 1) and not test(high), "nonmonotone sensitivity")
    return high


def diagnose(sample, trial):
    scope = budget(sample, trial)
    times = trial["elapsed"]

    def remaining(p, d):
        return deficits(times, scope, p, d)

    same(remaining(0, 0), sorted(trial["violations"]))
    answers = {
        "decode_only": crossing(lambda v: remaining(0, v)),
        "prefill_only": crossing(lambda v: remaining(v, 0)),
        "matched": crossing(lambda v: remaining(v, v)),
        "prefill_floor": crossing(lambda v: remaining(v, UNIT)),
    }
    blocked = remaining(UNIT, UNIT)
    need(
        (answers["matched"] is None) == bool(blocked)
        and (answers["matched"] == 0) == (not trial["violations"]),
        "misclassified eligibility",
    )
    if not trial["violations"]:
        path = "passed"
    elif blocked:
        path = "out_of_scope"
    elif answers["prefill_only"] is None and answers["decode_only"] is None:
        path = "both_required"
    elif answers["prefill_only"] is None:
        path = "decode_required"
    elif answers["decode_only"] is None:
        path = "prefill_required"
    else:
        path = "either"
    losses = Counter()
    for control in (0, 2):
        for metric in ("prefill", "decode", "checks", "outer", "wall"):
            losses[f"{control}:{metric}"] = times[metric][1] - times[metric][control]
        need(
            sum(
                losses[f"{control}:{metric}"]
                for metric in ("prefill", "decode", "checks", "outer")
            )
            == losses[f"{control}:wall"],
            "nonadditive root intervals",
        )
    return {
        "scope": scope,
        "necessary_ppm": answers,
        "path": path,
        "excluded": blocked,
        "delta_ns": dict(losses),
        "case": trial["case"],
        "cycle": trial["cycle"],
        "direction": trial["direction"],
        "control": trial["control"],
        "failures": sorted(trial["violations"]),
    }


def summarize(rows):
    paths = Counter(r["path"] for r in rows)
    costs = defaultdict(list)
    for r in rows:
        for k, q in r["necessary_ppm"].items():
            if q is not None and q:
                costs[k].append(q)
    return {
        "n": len(rows),
        "paths": dict(paths),
        "misses": len(rows) - paths["passed"],
        "eligible": {
            k: {"count": len(v), "median_ppm": median(v), "worst_ppm": max(v)}
            for k, v in costs.items()
        },
        "beyond": sorted({reason for r in rows for reason in r["excluded"]}),
    }


def analyze(raw, series):
    """Accept only past V345–346 observations that were already sealed."""
    from . import dream_dense349_memory as pinned

    need(
        pinned.sha(pinned.encode(series) + b"\n") == pinned.PINS["series346.json"],
        "different service trial",
    )
    lookup = {(t["case"], t["cycle"], t["control"], t["direction"]): t for t in series}
    need(len(lookup) == len(series) == 192, "incomplete service trial")
    result = []
    for i in range(18):
        key = f"wave345-timed-{i}.z"
        need(pinned.sha(raw[key]) == pinned.PINS[key], "foreign service clocks")
        wave = study.archive.unpack(raw[key])
        cycle = i // 6
        for panel in wave["panels"]:
            case = panel["case"]
            layout = study.live.schedule("timed", case, cycle)
            for offset in (0, 6):
                mode = "off" if layout[offset] == -2 else "shadow"
                for direction, j in enumerate((1, 3)):
                    entry = panel["records"][offset + j]
                    trial = lookup.pop((case, cycle, mode, direction))
                    result.append(diagnose(entry, trial))
    need(not lookup and len(result) == 192, "unmatched comparison")
    report = {
        "scope": "fixed_clock_sensitivity_only",
        "source": pinned.PINS["series346.json"],
        "views": {
            k: {
                arm: summarize(
                    [r for r in result if r["case"] in cases and r["control"] == arm]
                )
                for arm in ("off", "shadow")
            }
            for k, cases in study.VIEWS.items()
        },
        "cause_confirmed": False,
        "hardware_limit": False,
        "g2": False,
        "adopt": False,
        "training_labels": 0,
        "allowed_launches": 0,
    }
    return report, result
