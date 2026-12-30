"""Audit delivery ceilings directly on original graph completions and slot clocks.

No call to the product projection, selection or wave code. Sensitivity
is a descriptor of the already locked family and has no admission role.
"""

from collections import Counter
from copy import deepcopy
from math import ceil
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_ledger451_study as study
from .dream_match import need

same = study.same
RULE = "70063e7ef13297c39539b51fc7e9ae4f4ab26fedb8387235ab046d4ffc31b124"
CASES = {"pooled": (range(9), range(9, 16)), "55+55": ((0, 8), (13,))}
MODES = ("both", "bundle")
TIMES = ("observed", "double_speed", "removed")


def _points(row):
    """Charge work by independently recorded graph completion, before a deadline."""
    completed = []
    x = row["clock"]
    sequence = row["graph"]
    need(sequence and sequence[-1]["prefill"] is False, "missing final decode")
    used = set()
    for c in sequence[:-1]:
        need(
            c["prefill"] is True and not used.intersection(c["slots"]),
            "invalid output layout",
        )
        used.update(c["slots"])
        parts = c["detail_ns"]["other"].copy()
        same(sum(parts.values()), c["families_ns"]["other"])
        parts.pop("barriers", None)
        parts.pop("uncovered", None)
        stop = c["completed"]
        need(
            all(stop <= x[f"first{i}"] for i in c["slots"]),
            "deadline before graph completion",
        )
        completed.append((stop, parts))
    same(sorted(used), list(range(len(study.CASES[row["case"]]))))
    return completed


def _partition(samples):
    need(len(samples) == 384, "missing panel")
    clocks = {}
    for s in samples:
        key = (s["case"], s["arm"], s["cycle"], s["position"] % 6)
        need(
            key not in clocks and bool(s["graph"]) == (key[-1] in (1, 3)),
            "duplicate job or wrong observation",
        )
        clocks[key] = s
    per_case = {}
    by_direction = {}
    changes = {k: [] for k in MODES}
    for i in range(16):
        for arm in MODES:
            for cycle in (0, 1):
                for flag in (1, 3):
                    a, b, aa = (
                        clocks[i, arm, cycle, t]
                        for t in ((0, 1, 2) if flag == 1 else (4, 3, 5))
                    )
                    ax, bx, cx = (z["clock"]["wall"] for z in (a, b, aa))
                    values = (
                        bx / ax - 1,
                        bx / cx - 1,
                        bx / min(ax, cx) - 1,
                        abs(ax - cx) / min(ax, cx),
                    )
                    changes[arm].append(values)
                    by_direction.setdefault((arm, flag), []).append(values)
                    pts = _points(b)
                    work = Counter()
                    for _, parts in pts:
                        work.update(parts)
                    per_case.setdefault(i, []).append(
                        (arm, cycle, b["clock"], pts, work)
                    )
    return per_case, changes, by_direction


def _group(items, ids, mode=None, cycle=None):
    rows = [
        row
        for i in ids
        for row in items[i]
        if (mode is None or row[0] == mode) and (cycle is None or row[1] == cycle)
    ]
    need(rows, "empty split")
    work = Counter()
    for *_, v in rows:
        work.update(v)
    order = sorted(sorted(work), key=work.get, reverse=True)
    wall = sum(x[2]["wall"] for x in rows)
    return rows, work, order, wall


def _rank(items, ids, selected, mode=None, cycle=None):
    _, work, order, wall = _group(items, ids, mode, cycle)
    return {
        "first": order[0] if order else None,
        "rank": order.index(selected) + 1 if selected in order else None,
        "observed_ns": work[selected],
        "wall_ns": wall,
    }


def _costs(rows, pick, load):
    projected = {mode: [] for mode in TIMES}
    missing = 0
    for _, _, x, pts, work in rows:
        for i in range(
            len([k for k in x if k.startswith(load) and k[len(load) :].isdigit()])
        ):
            deadline = x[load + str(i)]
            charged = sum(
                weights.get(pick, 0) for stop, weights in pts if stop <= deadline
            )
            need(
                0 <= charged < deadline and (load == "first" or charged == work[pick]),
                "negative projection or late prefill",
            )
            missing += charged == 0
            projected["observed"].append(4 * deadline)
            projected["double_speed"].append(4 * deadline - 2 * charged)
            projected["removed"].append(4 * (deadline - charged))

    def reduce(clocks):
        n = len(clocks)
        need(n > 0, "empty deliveries")
        data = sorted(clocks)
        return {
            "median": (data[n // 2] + data[(n - 1) // 2]) // 2,
            "p95": data[-1 - n // 20],
            "max": max(data),
        }

    original = reduce(projected.pop("observed"))
    rest = {mode: reduce(q) for mode, q in projected.items()}
    return {
        "samples": len(projected["removed"]),
        "no_exposure": missing,
        "observed_quarter_ns": original,
        "projected_quarter_ns": rest,
        "fraction_reduction": {
            mode: {k: 1 - q[k] / v for k, v in original.items()}
            for mode, q in rest.items()
        },
    }


def _data(rows, pick):
    w = Counter()
    for *_, work in rows:
        w.update(work)
    return {
        "family": pick,
        "observed_ns": w[pick],
        "wall_ns": sum(x[2]["wall"] for x in rows),
        "waves": len(rows),
        "exposed_waves": sum(x[-1][pick] > 0 for x in rows),
        "delivery": {k: _costs(rows, pick, k) for k in ("first", "finish")},
    }


def _stats(changes):
    def describe(samples):
        n = len(samples)
        return {
            "n": n,
            "median": median(samples),
            "p95": sorted(samples)[ceil(n * 95 / 100) - 1],
            "max": max(samples),
        }

    return {
        k: describe([x[j] for x in changes])
        for j, k in enumerate(("vs_a", "vs_aa", "vs_faster_control", "control_spread"))
    }


def _view(items, discovery, held, expected):
    pick = expected["family"]
    need(_rank(items, discovery, pick)["first"] == pick, "different nomination")
    for label, ids in (("discovery", discovery), ("heldout", held)):
        _, work, order, wall = _group(items, ids)
        combined = expected[label]
        same(
            [combined[k] for k in ("work_ns", "order", "wall_ns")],
            [dict(work), order, wall],
        )
        for mode in MODES:
            rows, _, ranked, _ = _group(items, ids, mode)
            confirmed = _data(rows, pick)
            found = expected["evidence"][mode][label]
            same({k: found[k] for k in confirmed}, confirmed)
            same(found["rank"], ranked.index(pick) + 1 if pick in ranked else None)
    tests = [_rank(items, [j for j in discovery if i != j], pick) for i in discovery]
    opposite = [_rank(items, discovery, pick, cycle=i) for i in (0, 1)]
    support = {
        str(i): {mode: _rank(items, [i], pick, mode) for mode in MODES} for i in held
    }
    return {
        "family": pick,
        "omit_single": tests,
        "omit_cycle": opposite,
        "by_case": support,
        "leading_without_one_case": sum(x["rank"] == 1 for x in tests),
        "leading_in_cycles": sum(x["rank"] == 1 for x in opposite),
        "top_three_in_both": sum(
            all(x["rank"] in (1, 2, 3) for x in test.values())
            for test in support.values()
        ),
    }


def audit(samples, result):
    items, changes, by_direction = _partition(samples)
    same(
        result["observer_wall_change"],
        {mode: _stats(values) for mode, values in changes.items()},
    )
    return {
        "rule": RULE,
        "views": {
            name: _view(items, a, b, result["views"][name])
            for name, (a, b) in CASES.items()
        },
        "direction": {
            mode: [_stats(by_direction[mode, j]) for j in (1, 3)] for mode in MODES
        },
        "timings": 384,
        "delivery_statistics": 144,
        "production": False,
    }


def _corrupt(samples, result):
    for label in CASES:
        row = deepcopy(result)
        view = row["views"][label]
        view["family"] = "barriers"
        yield [label, "choice"], samples, row
        row = deepcopy(result)
        choice = row["views"][label]["family"]
        row["views"][label]["heldout"]["work_ns"][choice] += 1
        yield [label, "sum"], samples, row
        for arm in MODES:
            for split in ("discovery", "heldout"):
                for timing in ("first", "finish"):
                    for case in TIMES:
                        for k in ("median", "p95", "max"):
                            r = deepcopy(result)
                            measure = r["views"][label]["evidence"][arm][split][
                                "delivery"
                            ][timing]
                            if case == "observed":
                                measure["observed_quarter_ns"][k] += 1
                            else:
                                measure["projected_quarter_ns"][case][k] += 1
                            yield [label, arm, split, timing, case, k], samples, r
    yield ["missing"], [x for x in samples if x["case"] != 13], result
    original = next(x for x in samples if x["case"] == 13 and x["graph"])
    changed = deepcopy(original)
    changed["clock"]["first0"] = changed["graph"][0]["completed"] - 1
    yield ["moved"], [changed if x is original else x for x in samples], result


def stress(samples, result):
    caught = []
    for label, rows, d in _corrupt(samples, result):
        try:
            audit(rows, d)
        except ValueError:
            caught.append(label)
        else:
            raise ValueError(f"unnoticed mutation {label}")
    need(len({tuple(x) for x in caught}) == 150, "incomplete challenge")
    return {"refused": len(caught), "labels": sha(encode(caught))}
