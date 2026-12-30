"""Strict, CPU-only gate. Every intervention has its own two controls."""

from statistics import median

from . import dream_expert110_check as base
from .dream_match import need

CASES = [[11107, 2, 55], [11113, 2, 41], [11117, 2, 62], [11119, 2, 51], [11123, 2, 55]]
MODES = {"stock": (0,), "checked": (1,), "exact": (5, 2, 3), "timed": (4,)}
CHECKED = "5433a2a7167d7d30dec51a382146c35bbb056732792172ea6f31d7244ce675bc"
RELEASE = "ee91b97bc48090a3b6151f38b61bbc0b6396d673797c78104fe8c0663a91e8cf"


def order(mode, node):
    if mode == 4:
        first, second = (3, 2) if node % 2 else (2, 3)
        return [1, first, 1, first, 1, 1, 1, second, 1, second, 1, 1]
    return {1: [2, 3], 2: [2], 3: [3], 5: [1]}[mode]


def validate_run(a, b, arm, n, verify):
    for line in (a, b):
        need(
            len(line) == 10
            and all(type(x) is int for x in line)
            and line[0] == arm
            and 0 < line[1] <= line[2] < line[3],
            "wrong launch",
        )
        need(
            line[7:] == [4096 * n if verify else 0, 0, 0], "missing or different output"
        )
        x, y, z = line[4:7]
        need(min(x, y, z) >= 0, "negative work")
        if arm == 3:
            need(z > 0 and x + 2 * y + 3 * z == 16 * n, "bad packet coverage")
        else:
            need([x, y, z] == [16 * n if arm == 2 else 0, 0, 0], "wrong comparison")
    need(a[4:] == b[4:] and max(a[1], b[1]) <= min(a[2], b[2]), "thread disagreement")
    return max(a[3], b[3]) - min(a[2], b[2])


def timings(row):
    need(len(row["ops"]) == 6, "wrong full-depth count")
    result = {2: [0] * 6, 3: [0] * 6}
    mode = row["mode"]
    prev, end = row["window"]
    for node, workers in enumerate(row["ops"]):
        expected = order(mode, node)
        need(
            len(workers) == 2 and all(len(w) == len(expected) for w in workers),
            "worker/runs",
        )
        packets = {}
        for i, (arm, a, b) in enumerate(zip(expected, *workers, strict=True)):
            elapsed = validate_run(a, b, arm, row["case"][2], mode in (1, 4))
            need(prev <= min(a[1], b[1]) and max(a[3], b[3]) <= end, "overlap")
            prev = max(a[3], b[3])
            if mode == 4:
                which = expected[1 + i // 6 * 6]
                result[which][i % 6] += elapsed
            if arm == 3:
                need(packets.setdefault(arm, a[4:7]) == a[4:7], "route changed")
    return result


def validate(panel, stage, identity, stock=None):
    binary = {
        "stock": base.STOCK,
        "checked": CHECKED,
        "exact": RELEASE,
        "timed": RELEASE,
    }[stage]
    base.panel(panel, stage, identity, binary, CASES, MODES[stage], stock)
    if stage != "stock":
        for row in panel["records"]:
            timings(row)


def compare(records):
    need(
        [r["case"] for r in records] == CASES and all(r["mode"] == 4 for r in records),
        "partial timing",
    )
    outcomes = []
    for row in records:
        times = timings(row)
        for arm in (2, 3):
            a, b, c, d, e, f = times[arm]
            for i, clocks in enumerate(([a, b, c], [e, d, f])):
                outcomes.append(
                    {
                        "case": row["case"],
                        "arm": arm,
                        "direction": i,
                        "ns": clocks,
                        "saving": 1 - clocks[1] / min(clocks[0], clocks[2]),
                    }
                )
    report = {}
    for arm in (2, 3):
        margins = [r["saving"] for r in outcomes if r["arm"] == arm]
        report[str(arm)] = {
            "strict_wins": sum(m > 0 for m in margins),
            "median_saving": median(margins),
            "minimum_saving": min(margins),
            "eligible": min(margins) > 0,
        }
    differences = [
        r["saving"] - s["saving"]
        for s, r in zip(
            [v for v in outcomes if v["arm"] == 2],
            [v for v in outcomes if v["arm"] == 3],
            strict=True,
        )
    ]
    return {
        "rows": outcomes,
        "arms": report,
        "relative_margin_difference": differences,
        "consistent_preference": min(differences) > 0,
        "cause_confirmed": False,
        "service_transfer": None,
        "adopt": False,
    }
