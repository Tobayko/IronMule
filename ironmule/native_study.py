"""Offline replay of a counterbalanced two-thread CPU bottleneck survey.

An upstream verifier must attest program execution and output correctness.
A caller-supplied digest protects this transfer from accidental changes. It
cannot establish that measured data came from a device or authorize adoption.
"""

import json
from itertools import pairwise
from statistics import median

from . import arrival_plan
from . import native_exposure as site
from ._experience_store import encode, sha
from .engine_evidence import TRIPLETS
from .trial_evidence import LIMIT
from .trial_history import digest, integer, require

FORMAT = "native-exposure-1"
ARMS = ("both", "bundle")
ORDERS = ("A_B_AA", "B_A_AA")
SPLITS = ("discovery", "heldout")
KEYS = (
    "hardware",
    "model",
    "observer",
    "parent",
    "stock",
    "protocol",
    "verification",
    "observations",
)
CYCLES = 2


def _keys(obj, allowed):
    require(type(obj) is dict and set(obj) == set(allowed))


def _region(obj):
    _keys(obj, ("begin", "end", "slots", "residual", "work", "barriers", "gaps"))
    require(
        type(obj["slots"]) is list
        and type(obj["work"]) is dict
        and all(integer(obj[k], 0, site.MAX) for k in ("barriers", "gaps"))
    )
    r = site.Region(
        obj["begin"],
        obj["end"],
        tuple(obj["slots"]),
        obj["residual"],
        tuple(sorted(obj["work"].items())),
    )
    require(sum(c for _, c in r.work) + obj["barriers"] + obj["gaps"] == r.residual)
    return r


def _run(row, active, n):
    _keys(row, ("start", "end", "wall", "first", "finish", "observed", "regions"))
    require(
        all(integer(row[k], 1, site.MAX) for k in ("start", "end", "wall"))
        and row["wall"] < row["end"] - row["start"]
        and row["observed"] is active
        and type(row["regions"]) is list
        and all(
            type(row[k]) is list
            and len(row[k]) == n
            and all(integer(t, 1, site.MAX) for t in row[k])
            for k in ("first", "finish")
        )
        and max(row["first"]) < min(row["finish"]) <= max(row["finish"]) <= row["wall"]
    )
    if not active:
        require(not row["regions"])
        return None
    require(1 <= len(row["regions"]) <= n)
    return site.Wave(
        row["wall"],
        tuple(row["first"]),
        tuple(row["finish"]),
        tuple(_region(r) for r in row["regions"]),
    )


def _stats(values):
    x = sorted(values)
    return {
        "n": len(x),
        "median": median(x),
        "p95": x[(95 * len(x) - 1) // 100],
        "max": x[-1],
    }


def _task(index, task, spans, seen):
    _keys(task, ("split", "lengths", "prompts", "blocks"))
    require(
        task["split"] in SPLITS
        and type(task["lengths"]) is list
        and type(task["prompts"]) is list
    )
    n = len(task["lengths"])
    require(
        2 <= n == len(task["prompts"]) <= 16
        and all(integer(x, 4, 160) for x in task["lengths"])
    )
    for p in task["prompts"]:
        require(digest(p) and p not in seen)
        seen.add(p)
    blocks = task["blocks"]
    require(type(blocks) is list and len(blocks) == CYCLES * 2)
    selected = {a: [] for a in ARMS}
    overhead = {a: [] for a in ARMS}
    layout = tuple(
        tuple(slots)
        for op, slots, _ in arrival_plan.layout(task["lengths"], n)
        if op == "prefill"
    )
    stop = 0
    for j, item in enumerate(blocks):
        cycle, rank = divmod(j, 2)
        arm = ARMS[(index + cycle + rank) % 2]
        _keys(item, ("arm", "cycle", "runs"))
        rows = item["runs"]
        require(
            integer(item["cycle"], cycle, cycle)
            and arm == item["arm"]
            and type(rows) is list
            and len(rows) == 6
        )
        for pos, row in enumerate(rows):
            wave = _run(row, pos in (1, 3), n)
            require(stop < row["start"])
            stop = row["end"]
            require(
                all(
                    max(row["first"][i] for i in a) <= min(row["first"][i] for i in b)
                    for a, b in pairwise(layout)
                )
            )
            if wave is not None:
                slots = tuple(r.slots for r in wave.windows)
                require(layout == slots)
                selected[arm].append(wave)
        spans.append((rows[0]["start"], stop, cycle, index, rank))
        for a, b, aa in TRIPLETS:
            first, mid, last = (rows[t]["wall"] for t in (a, b, aa))
            overhead[arm].append(
                (
                    mid / first - 1,
                    mid / last - 1,
                    mid / min(first, last) - 1,
                    abs(first - last) / min(first, last),
                )
            )
    return selected, overhead


def restore(payload, expected):
    require(
        type(payload) is bytes
        and 0 < len(payload) <= LIMIT
        and digest(expected)
        and sha(payload) == expected
    )
    try:
        data = json.loads(payload)
        require(encode(data) + b"\n" == payload)
        _keys(data, ("schema", "identity", "tasks", "orders", "arms"))
        require(
            data["schema"] == FORMAT
            and data["arms"] == list(ARMS)
            and data["orders"] == list(ORDERS)
        )
        identity = data["identity"]
        _keys(identity, KEYS)
        require(
            all(digest(x) for x in identity.values())
            and len(set(identity.values())) == len(KEYS)
        )
        tasks = data["tasks"]
        require(type(tasks) is list and 2 <= len(tasks) <= 64)
        spans = []
        seen = set()
        records = [_task(i, row, spans, seen) for i, row in enumerate(tasks)]
        require({t["split"] for t in tasks} == set(SPLITS))
        seq = sorted(spans)
        require(all(a[1] < b[0] and a[2] <= b[2] for a, b in pairwise(seq)))
        # Every pair of adjacent mode blocks for one case is contiguous.
        require(
            all(
                x[4] == 0 and y[4] == 1 and x[2:4] == y[2:4]
                for x, y in zip(seq[::2], seq[1::2], strict=True)
            )
        )
        return data, records
    except (TypeError, KeyError, IndexError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid native exposure study") from exc


def _select(records, ids):
    rows = tuple(x for i in ids for a in ARMS for x in records[i][0][a])
    return site.rank(rows)


def _view(records, training, held):
    before = _select(records, training)
    pick = before["candidate"]
    if pick is None:
        return {
            "action": "pause",
            "reason": "no identifiable residual work",
            "supports_isolation": False,
        }
    after = _select(records, held)
    answers = {}
    supported = True
    for arm in ARMS:
        b, a = (
            site.conditional(tuple(x for i in ids for x in records[i][0][arm]), pick)
            for ids in (training, held)
        )
        supported = (
            supported
            and a["rank"] is not None
            and a["rank"] <= 3
            and a["observed_ns"] > 0
        )
        answers[arm] = {
            "discovery": b,
            "heldout": a,
            "share_error": a["share"] - b["share"],
        }
    return {
        "family": pick,
        "discovery": before,
        "heldout": after,
        "evidence": answers,
        "supports_isolation": supported,
        "action": "investigate_in_isolation" if supported else "pause",
    }


def report(payload, expected):
    data, records = restore(payload, expected)
    tasks = data["tasks"]
    train, held = ([i for i, t in enumerate(tasks) if t["split"] == s] for s in SPLITS)
    views = {"pooled": _view(records, train, held)}
    for size in sorted({tuple(t["lengths"]) for t in tasks}):
        left, right = (
            [i for i in ids if tuple(tasks[i]["lengths"]) == size]
            for ids in (train, held)
        )
        if left and right:
            views["+".join(map(str, size))] = _view(records, left, right)
    behind = {}
    for arm in ARMS:
        changes = [v for _, by_arm in records for v in by_arm[arm]]
        behind[arm] = {
            k: _stats(row[j] for row in changes)
            for j, k in enumerate(
                ("vs_a", "vs_aa", "vs_faster_control", "control_spread")
            )
        }
    return {
        "format": FORMAT,
        "identity": data["identity"],
        "tasks": len(tasks),
        "prompts": sum(len(t["lengths"]) for t in tasks),
        "controls_per_observation": 2,
        "orders": list(ORDERS),
        "waves": len(tasks) * 24,
        "observer_wall_change": behind,
        "views": views,
        "timing_scope": "instrumented CPU, two output tokens, fixed delivery order",
        "claim": "hypothesis_only",
        "measured_speedup": None,
        "can_launch": False,
        "can_promote": False,
        "g2": False,
    }
