"""Cold pairs on one excerpt. No HTTP, GPU, comparison to vLLM or promotion."""

from statistics import median

from . import dream_expert111_check as op
from .dream_match import need

CASES = [[11201, 2, 55], [11209, 2, 37], [11213, 2, 64], [11219, 2, 47], [11227, 2, 55]]
SCHEDULE = {"stock": (0,), "checked": (1,), "timed": (5, 3, 5, 3, 5, 5)}
METRICS = ("prefill", "first", "finish", "wall")
SLOTS = ("first0", "first1", "finish0", "finish1")


def forecast(previous, assessment, isolated):
    need(
        previous["next"] == "fresh_pair_consumption"
        and previous["eligible_cpu_arms"] == ["2", "3"]
        and isolated["consistent_preference"]
        and previous["arms"] == isolated["arms"],
        "no supported arm",
    )
    share = assessment["cases"][0]
    need(
        share["case"] == [11037, 2, 55]
        and share["eligible"]
        and 0 < share["matrix_share"] < 1,
        "wrong profile",
    )
    return {
        "arm": 3,
        "control": 5,
        "expect_saving_55": share["matrix_share"]
        * previous["arms"]["3"]["median_saving"],
        "objective": "prefill",
        "require_positive": list(METRICS + SLOTS),
        "cases": CASES,
        "schedule": list(SCHEDULE["timed"]),
        "max_trials": 1,
    }


def measure(row):
    for key in ("first", "finish", "run", "decode", "window"):
        need(
            len(row[key]) == 2 and all(op.base.number(t) for t in row[key]),
            "missing clock",
        )
    start, end = row["run"]
    left, right = row["window"]
    first, last = row["first"], row["finish"]
    middle, stop = row["decode"]
    need(
        start <= left < right <= min(first)
        and max(first) <= middle < stop <= min(last)
        and max(last) <= end,
        "nested clock",
    )
    if row["mode"]:
        op.timings(row)
    dot = 0
    if row["mode"] in (3, 5):
        for (a,), (b,) in row["ops"]:
            dot += max(a[3], b[3]) - min(a[2], b[2])
        need(0 < dot < right - left, "wrong intervention")
    values = {
        "prefill": right - left,
        "first": max(first) - start,
        "finish": max(last) - start,
        "wall": end - start,
        **dict(zip(SLOTS, [x - start for x in first + last], strict=True)),
    }
    # Exclusive nested windows. Includes observer work in the outer residual.
    parts = {
        "dot": dot,
        "prefill_other": right - left - dot,
        "decode": stop - middle,
        "outer": end - start - (right - left) - (stop - middle),
    }
    need(min(parts.values()) >= 0 and sum(parts.values()) == values["wall"], "overlap")
    return values, parts


def validate(panel, stage, identity, stock=None):
    binary = {"stock": op.base.STOCK, "checked": op.CHECKED, "timed": op.RELEASE}[stage]
    op.base.panel(panel, stage, identity, binary, CASES, SCHEDULE[stage], stock)
    cursor = 0
    for row in panel["records"]:
        measure(row)
        need(cursor < row["run"][0], "overlapping requests")
        cursor = row["run"][1]


def assess(panel, identity, stock, plan):
    validate(panel, "timed", identity, stock)
    rows = panel["records"]
    contrasts = []
    for i, case in enumerate(CASES):
        for direction, order in enumerate(((0, 1, 2), (4, 3, 5))):
            readings = [measure(rows[6 * i + j]) for j in order]
            triple = {k: [r[0][k] for r in readings] for k in METRICS + SLOTS}
            savings = {k: 1 - b / min(a, c) for k, (a, b, c) in triple.items()}
            misses = [k for k, value in savings.items() if value <= 0]
            error = (
                savings["prefill"] - plan["expect_saving_55"] if case[2] == 55 else None
            )
            contrasts.append(
                {
                    "case": case,
                    "direction": direction,
                    "ns": triple,
                    "parts": [r[1] for r in readings],
                    "saving": savings,
                    "misses": misses,
                    "error_55": error,
                }
            )
    summary = {}
    for k in METRICS + SLOTS:
        values = [c["saving"][k] for c in contrasts]
        summary[k] = {
            "strict_wins": sum(v > 0 for v in values),
            "median_saving": median(values),
            "worst": min(values),
        }
    return {
        "contrasts": contrasts,
        "summary": summary,
        "mae_55": sum(
            abs(x["error_55"]) for x in contrasts if x["error_55"] is not None
        )
        / 4,
        "all_positive": all(not c["misses"] for c in contrasts),
        "measured_scope": "four_block_cpu_with_observers",
        "cause_confirmed": False,
        "service_transfer": None,
        "adopt": False,
    }
