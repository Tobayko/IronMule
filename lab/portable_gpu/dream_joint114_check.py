"""Reconcile both Q8_0 and Q4_K treatments. Isolated comparisons, no activation."""

from statistics import median

from . import dream_expert112_check as pair
from .dream_match import need

CASES = [[11401, 2, 55], [11411, 2, 48], [11413, 2, 61], [11419, 2, 39], [11423, 2, 64]]
SCHEDULE = {"stock": (0,), "checked": (1,), "exact": (5, 2, 3), "timed": (4,)}
SAN = "6edb04f3f4a8cfec15a0e028bdcf2c72ac3e6814b2065da44af7efc2e581dc00"
RELEASE = "139c211efd4523d951008603145e00346e4b0f8c3cde640683647994f02b3d09"


def events(row):
    i = CASES.index(row["case"])
    n = row["case"][2]
    mode = row["mode"]
    q4 = 1 if mode == 1 else 3 if mode else 0
    need(type(row["q4"]) is int and row["q4"] == q4, "wrong joint assignment")
    pair.measure({**row, "mode": q4})
    if mode == 0:
        need(row["dense"] == [], "instrumented reference")
        return []
    order = pair.op.order(mode, i)
    need(
        len(row["dense"]) == 2 and all(len(w) == len(order) for w in row["dense"]),
        "dense census",
    )
    cursor = max(w[-1][3] for w in row["ops"][-1])
    end = row["window"][1]
    result = []
    for arm, a, b in zip(order, *row["dense"], strict=True):
        count = 8192 * n
        checked = count if mode in (1, 4) else 0
        packed = {1: 0, 2: 192, 3: 72}[arm] * 64 * n
        for line in (a, b):
            need(
                len(line) == 10
                and all(type(x) is int for x in line)
                and line[0] == arm
                and cursor <= line[1] <= line[2] <= line[3] < line[4] <= end,
                "invalid execution",
            )
            need(
                (line[3] == line[2]) == (arm == 1)
                and line[5:] == [packed, count, checked, 0, 0],
                "incomplete or different result",
            )
        start = min(a[2], b[2])
        need(max(a[1], b[1]) <= start, "early launch")
        cursor = max(a[4], b[4])
        result.append(
            {
                "arm": arm,
                "total_ns": cursor - start,
                "preparation_ns": [a[3] - a[2], b[3] - b[2]],
                "bytes_per_worker": packed,
            }
        )
    return result


def validate(panel, stage, identity, stock=None):
    binary = {
        "stock": pair.op.base.STOCK,
        "checked": SAN,
        "exact": RELEASE,
        "timed": RELEASE,
    }[stage]
    pair.op.base.panel(panel, stage, identity, binary, CASES, SCHEDULE[stage], stock)
    prev = 0
    for row in panel["records"]:
        need(row["run"][0] > prev, "overlap")
        events(row)
        prev = row["run"][1]


def assess(panel, identity, stock):
    validate(panel, "timed", identity, stock)
    results = []
    for row in panel["records"]:
        history = events(row)
        for arm in (2, 3):
            start = 0 if history[1]["arm"] == arm else 6
            for direction, order in enumerate(((0, 1, 2), (4, 3, 5))):
                triple = [history[start + i] for i in order]
                a, b, c = [r["total_ns"] for r in triple]
                results.append(
                    {
                        "case": row["case"],
                        "direction": direction,
                        "arm": arm,
                        "ns": [a, b, c],
                        "saving": 1 - b / min(a, c),
                        "prep": triple[1]["preparation_ns"],
                        "bytes": triple[1]["bytes_per_worker"],
                    }
                )
    arms = {}
    for arm in (2, 3):
        values = [x["saving"] for x in results if x["arm"] == arm]
        arms[str(arm)] = {
            "strict_wins": sum(v > 0 for v in values),
            "median": median(values),
            "worst": min(values),
            "eligible": min(values) > 0,
        }
    differences = [
        b["saving"] - a["saving"]
        for a, b in zip(
            [x for x in results if x["arm"] == 2],
            [x for x in results if x["arm"] == 3],
            strict=True,
        )
    ]
    return {
        "contrasts": results,
        "arms": arms,
        "relative_advantage": differences,
        "forecast_hits": sum(v > 0 for v in differences),
        "next": "holdout_joint"
        if arms["3"]["eligible"] and min(differences) > 0
        else "retire_layout",
        "cause_confirmed": False,
        "service_transfer": None,
        "adopt": False,
    }
