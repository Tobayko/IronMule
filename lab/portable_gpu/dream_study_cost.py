"""Audit successful, namespaced compile and laboratory workers with no omissions.

Durations are wall time per worker. The sum is work, not the elapsed time of
the experiment. Reject a gap, duplicate key or mismatching supervisor record.
"""

import json
from collections import Counter

from ironmule._experience_store import sha

from .dream_match import need
from .dream_pairs494_counters import digest, get, same


def _ingest(row, steps):
    if type(row) is list:
        for x in row:
            _ingest(x, steps)
    if type(row) is dict:
        if "monitor" in row and "tag" in row:
            same(steps.setdefault(row["tag"], row), row)
        for v in row.values():
            _ingest(v, steps)


def verified_cost(raw, edition, expected, units):
    """Check receipts and time bounds for a study with no withheld workers."""
    inventory = get(raw, "inventory" + edition)
    monitors = get(raw, "monitors" + edition)
    need(
        inventory == sorted(set(inventory))
        and len(monitors) == expected
        and set(monitors) == {k for k in inventory if k.endswith(".monitor")},
        "incomplete inventory",
    )
    steps = {}
    for k in inventory:
        if k.endswith(".json"):
            _ingest(json.loads(raw[k]), steps)
    need(set(monitors) == {k + ".monitor" for k in steps}, "unbound supervisor")
    times = {}
    for tag, row in steps.items():
        data = monitors[tag + ".monitor"]
        need(
            type(data) is str
            and tag.isascii()
            and tag.isalnum()
            and 0 < len(data) <= 4096
            and len(data.splitlines()) == 2
            and data.endswith("\n")
            and sha(data.encode("ascii")) == row["monitor"],
            "missing supervisor report",
        )
        start, exit_code = map(json.loads, data.splitlines())
        need(
            type(start.get("child-pid")) is int and start["child-pid"] > 0,
            "invalid worker",
        )
        same(exit_code, {"exit-code": 0})
        need(
            type(row["status"]) is int
            and row["status"] == 0
            and row["children"] == []
            and all(digest(row[k]) for k in ("argv", "stdout", "stderr"))
            and type(row["elapsed_ns"]) is int
            and row["elapsed_ns"] > 0,
            "worker incomplete",
        )
        times[tag] = row["elapsed_ns"]
    builds = get(raw, "native" + edition)
    parts = builds["parts"]
    arms = {x[0] for x in parts}
    need(
        len(arms) == units
        and len(parts) == units * 3
        and builds["private"]
        and not builds["execute"],
        "different build count",
    )
    compilation = Counter()
    for arm in sorted(arms):
        data = get(raw, "built-" + arm + "a")
        need(
            not data["device_execution"] and len(data["stages"]) == 8, "invalid compile"
        )
        for i, row in enumerate(data["stages"]):
            tag = arm + "a" + str(i)
            same(steps[tag], row)
            compilation[arm] += times[tag]
        selected = [v for v in parts if v[0] == arm]
        same([v[1] for v in selected], ["object", "ptx", "cubin"])
        for _, field, n, s in selected:
            need(
                type(n) is int and 0 < n < 32 << 20 and data[field] == s and digest(s),
                "bad component",
            )
    return {
        "bound": len(steps),
        "uncredited": [],
        "elapsed_ns": sum(times.values()),
        "compiler_units": units,
        "compile_ns": compilation.total(),
        "compilation": dict(compilation),
        "device": False,
    }
