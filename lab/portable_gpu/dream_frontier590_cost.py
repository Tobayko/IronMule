"""Bind every completed worker, and separately retain the stopped CUDA build.

Three completed substeps survive in the launcher log. The diagnostic
itself only has a bounded interval and a supervisor receipt. Never set its
duration to zero, or count this as an extra candidate or training point.
"""

import json
from collections import Counter

from ironmule._experience_store import encode, sha

from .dream_match import need
from .dream_pairs494_counters import digest, get, same
from .dream_study_cost import _ingest


def interrupted(raw, monitors):
    before = get(raw, "begin574")
    after = get(raw, "begin574b")
    lock = get(raw, "lock574b")
    pins = lock["pins"]
    need(
        get(raw, "lock574")["draft"] == sha(encode(before))
        and lock["draft"] == sha(encode(after))
        and before["units"]["0"] == after["units"]["0"]
        and all(before["units"][k] != after["units"][k] for k in "1234567")
        and before["recipe"] == after["recipe"]
        and "built-affine5741a.json" not in raw
        and b"(unclean diagnostic)" in raw["build574.err"]
        and pins["build574.err"] == get(raw, "retained590")["build574.err"][0]
        and pins["affine5741a3.stderr"]
        == sha(raw["affine5741a3.stderr"])
        == "24cd9f38daed33d1c6996065d64647ee2b531e1f6fcc75042dcf08bc37caa4bf"
        and raw["affine5741a3.stderr"].count(b"warning #177-D:") == 8
        and all(
            pins[k] == sha(raw[k])
            for k in (
                "begin574.json",
                "lock574.json",
                "repair574.md",
                "build574.log",
                "activation574.before",
                "test574.before",
                "trace575.before",
            )
        ),
        "unproven abort",
    )
    same(
        get(raw, "spent-affine5741a"),
        {"arm": "affine5741", "begin": sha(raw["begin574.json"])},
    )
    credit = 0
    rows = [
        line.split()
        for line in raw["build574.log"].decode("ascii").splitlines()
        if line.startswith("affine5741a")
    ]
    need(len(rows) == 3, "open step")
    for j, (tag, index, duration) in enumerate(rows):
        need(
            tag == "affine5741a"
            and index == str(j)
            and int(duration) > 0
            and str(int(duration)) == duration,
            "missing duration",
        )
        credit += int(duration)
    bound = lock["t"] - get(raw, "window-affine5740")["end"]
    need(0 < credit < bound, "missing stop window")
    stops = {"affine5741a" + str(i) for i in range(4)}
    for tag in stops:
        file = tag + ".monitor"
        need(
            file in monitors and sha(monitors[file].encode("ascii")) == pins[file],
            "unbound stop",
        )
    return stops, credit, bound


def cost(raw):
    """Treat the four partial launcher steps separately, with a bound on the gap."""
    edition, expected, units = "590", 626, 15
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
    stops, credit, limit = interrupted(raw, monitors)
    need(
        not stops.intersection(steps)
        and set(monitors) == {k + ".monitor" for k in set(steps) | stops},
        "unbound supervisor",
    )
    for name in stops:
        first, last = map(json.loads, monitors[name + ".monitor"].splitlines())
        need(
            type(first.get("child-pid")) is int and first["child-pid"] > 0,
            "invalid stop",
        )
        same(last, {"exit-code": 0})
    times = {}
    for tag, row in steps.items():
        data = monitors[tag + ".monitor"]
        need(
            type(data) is str
            and tag.isascii()
            and (tag.isalnum() or tag in {f"capture571-{i}" for i in range(6)})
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
        "uncredited": ["affine5741a3"],
        "interrupted_steps": len(stops),
        "logged_steps_ns": credit,
        "diagnostic_bound_ns": limit - credit,
        "known_elapsed_ns": sum(times.values()) + credit,
        "monitors": len(monitors),
        "elapsed_ns": sum(times.values()),
        "compiler_units": units,
        "compile_ns": compilation.total(),
        "compilation": dict(compilation),
        "device": False,
    }
