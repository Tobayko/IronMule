"""Frozen-clock sensitivity analysis for rejected transfers, never a new score."""

from collections import Counter
from fractions import Fraction
from statistics import median

from . import dream_dense_live_study as study
from .dream_match import need

live = study.live
same = live.same
UNIT = 1_000_000


def exposure(sample):
    """For each completed request count only already finished projections."""
    wave = sample["wave"]
    start, stop = wave["run"]
    spans = []
    for group in sample["dense"]:
        ledger = group["ledger"]
        for k in range(4):
            workers = ledger[k], ledger[k + 4]
            a = min(w[0] for w in workers)
            b = max(w[3] for w in workers)
            need(
                start <= a < b <= stop and (not spans or spans[-1][1] <= a),
                "projection overlap",
            )
            spans.append((a, b))
    need(len(spans) == 4 * len(sample["dense"]) > 0, "empty dispatch")

    def before(event):
        need(
            start < event <= stop and not any(a < event < b for a, b in spans),
            "incomplete interval",
        )
        return sum(b - a for a, b in spans if b <= event)

    by_slot = {k: [before(t) for t in wave[k]] for k in ("first", "finish")}
    total = before(stop)
    need(
        all(v == total for v in by_slot["finish"]) and min(by_slot["first"]) > 0,
        "unexpected emission order",
    )
    return total, by_slot


def deficits(trial, total, by_slot, fraction):
    """Scale integer clocks so equalities, medians and p95 stay exact."""
    need(type(fraction) is int and 0 <= fraction <= UNIT, "invalid removal")
    numbers = trial["elapsed"]
    tested = {k: numbers[k][1] * UNIT - total * fraction for k in ("wall", "prefill")}
    for label, metric in (("first", "ttft"), ("finish", "latency")):
        values = []
        for i, window in enumerate(by_slot[label]):
            key = label + str(i)
            val = numbers[key][1] * UNIT - window * fraction
            values.append(val)
            tested[key] = val
        tested[label] = max(values)
        tested[metric + "_p95"] = study.paired.quantile(values)
        ordered = sorted(values)
        k = len(ordered) // 2
        tested[metric + "_median"] = Fraction(
            ordered[k] + ordered[(len(ordered) - 1) // 2], 2
        )
    need(min(tested.values()) > 0, "overstated dense budget")
    return [k for k, x in tested.items() if x >= Fraction(min(numbers[k][::2])) * UNIT]


def requirement(trial, window, by_slot):
    """Minimum further proportional removal (one ppm grid), or an impossibility."""
    miss = deficits(trial, window, by_slot, 0)
    same(sorted(miss), sorted(trial["violations"]))
    if not miss:
        return 0, []
    blocked = deficits(trial, window, by_slot, UNIT)
    if blocked:
        return None, blocked
    low, high = 0, UNIT
    while low + 1 < high:
        mid = (low + high) // 2
        if deficits(trial, window, by_slot, mid):
            low = mid
        else:
            high = mid
    need(
        deficits(trial, window, by_slot, high - 1)
        and not deficits(trial, window, by_slot, high),
        "bad crossing",
    )
    return high, []


def derive(raw, series):
    """The caller must validate the complete trial and all hashes first."""
    records = []
    lookup = {(t["case"], t["cycle"], t["control"], t["direction"]): t for t in series}
    need(len(lookup) == len(series) == 192, "incomplete comparison")
    for index in range(18):
        doc = study.archive.unpack(raw[f"wave345-timed-{index}.z"])
        cycle = index // 6
        for panel in doc["panels"]:
            i = panel["case"]
            layout = live.schedule("timed", i, cycle)
            for pos in (0, 6):
                name = "off" if layout[pos] == -2 else "shadow"
                for direction, j in enumerate((1, 3)):
                    sample = panel["records"][pos + j]
                    trial = lookup[i, cycle, name, direction]
                    need(sample["arm"] == live.ARM, "different intervention")
                    window, by_slot = exposure(sample)
                    same(window, trial["candidate_clock"]["dense"])
                    minimum, blocked = requirement(trial, window, by_slot)
                    records.append(
                        {
                            "case": i,
                            "cycle": cycle,
                            "control": name,
                            "order": direction,
                            "observed_pass": not trial["violations"],
                            "exposure_ns": by_slot,
                            "candidate_ns": window,
                            "share": window / trial["elapsed"]["wall"][1],
                            "required_ppm": minimum,
                            "still_blocked": blocked,
                        }
                    )
    need(len(records) == len(series), "omitted comparison")
    return records


def aggregate(rows):
    thresholds = [
        v["required_ppm"]
        for v in rows
        if v["required_ppm"] is not None and not v["observed_pass"]
    ]
    return {
        "n": len(rows),
        "already_passed": sum(v["observed_pass"] for v in rows),
        "still_blocked": sum(v["required_ppm"] is None for v in rows),
        "if_half_still_blocked": sum(
            v["required_ppm"] is None or v["required_ppm"] > UNIT // 2 for v in rows
        ),
        "median_needed_ppm_if_reachable": median(thresholds) if thresholds else None,
        "observed_median_share": median(v["share"] for v in rows),
        "unresolved": dict(Counter(k for v in rows for k in v["still_blocked"])),
    }


def estimate(raw, series):
    rows = derive(raw, series)
    return {
        "views": {
            k: {
                arm: aggregate(
                    [v for v in rows if v["case"] in cases and v["control"] == arm]
                )
                for arm in ("off", "shadow")
            }
            for k, cases in study.VIEWS.items()
        },
        "method": "remove_only_existing_dense_intervals_hold_all_other_work_fixed",
        "counterfactual": True,
        "adopt": False,
        "training_labels": 0,
        "g2": False,
        "hardware_limit": False,
        "device_effect": None,
    }, rows
