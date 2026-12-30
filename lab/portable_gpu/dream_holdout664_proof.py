"""Verify every writer launch against a prior ordered, private projection."""

import json

from ironmule._experience_store import encode, sha

from . import dream_holdout661_verify as hold
from . import dream_matrix413_verify as original
from .dream_match import need
from .dream_pairs494_counters import digest, same

N = 111
WIDTH = 9
TASKS = 78
CPU = "a34785bc06ede1fd1de5e6e691eb8a8183a7a016e5043cbef1e1d3419feadcb3"
PROGRAMS = {
    "plain": "37d5823c8160b8e0173643801873e81f15301895814b5dc1079579f5a9013956",
    "tagged": "b5da6d8c3698f86f0a7d30728a828d2f5730eebaac1180e54fff7f60d201d9c8",
}
ARGS = ["/bin198/host"]
ORDERS = hold.ORDERS


def tag(index):
    need(type(index) is int and 0 <= index < TASKS, "wrong step")
    return f"shape664x{index:02}" + ORDERS[index % 6]


def layout(index):
    need(type(index) is int and 0 <= index < TASKS, "invalid index")
    offset = index // 6 * WIDTH
    return (
        offset,
        min(N - offset, WIDTH),
        "tagged" if ORDERS[index % 6] == "B" else "plain",
    )


def expected(job, position, previous, t):
    j, n, key = layout(position)
    same([job["offset"], job["length"]], [j, n])
    need(
        digest(previous)
        and digest(job["input"])
        and digest(job[key])
        and type(t) is int
        and t > 0,
        "invalid reservation",
    )
    return {
        "tag": tag(position),
        "position": position,
        "source": CPU,
        "ir": PROGRAMS[key],
        "input": job["input"],
        "expected": job[key],
        "length": n,
        "prior": previous,
        "t": t,
    }


def monitor(raw, seen):
    need(
        type(raw) is str
        and raw.isascii()
        and len(raw) <= 4096
        and raw.count("\n") == 2
        and raw.endswith("\n"),
        "monitor format",
    )

    def unique(items):
        need(len(dict(items)) == len(items), "monitor repeated field")
        return dict(items)

    obj, end = [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]
    same(end, {"exit-code": 0})
    need(
        set(obj) == {"child-pid", *(k + "-namespace" for k in original.NS)}
        and all(map(original.index, obj.values()))
        and len(set(obj.values())) == 7
        and obj["child-pid"] not in seen,
        "lost isolation",
    )
    seen.add(obj["child-pid"])
    return sha(raw.encode("ascii"))


def audit(job, position, previous, row, end, seen):
    same(sorted(row), ["claim", "finished", "monitor", "step"])
    claim = row["claim"]
    tick = claim["t"]
    same(claim, expected(job, position, previous, tick))
    elapsed = row["step"]["elapsed_ns"]
    need(
        type(elapsed) is int
        and elapsed > 0
        and type(row["finished"]) is int
        and end < tick
        and tick + elapsed <= row["finished"],
        "overlap",
    )
    signed = monitor(row["monitor"], seen)
    same(
        row["step"],
        {
            "tag": tag(position),
            "argv": sha(encode(ARGS)),
            "monitor": signed,
            "elapsed_ns": elapsed,
            "status": 0,
            "children": [],
            "stderr": sha(b""),
            "stdout": claim["expected"],
        },
    )
    return sha(encode([previous, row]))


def verify(plan, start, rows, close):
    same(plan["programs"], PROGRAMS)
    need(
        plan["cpu"] == CPU
        and type(rows) is list
        and len(rows) == TASKS
        and len(plan["chunks"]) == 13
        and start["book"] == sha(encode(plan))
        and start["start"] > plan["t"],
        "unplanned writer",
    )
    seen = set()
    end = start["start"]
    previous = sha(encode(start))
    measured = {"tagged": 0, "plain": 0}
    reviewed = 0
    for i, rec in enumerate(rows):
        job = plan["chunks"][i // 6]
        previous = audit(job, i, previous, rec, end, seen)
        end = rec["finished"]
        _, n, key = layout(i)
        measured[key] += rec["step"]["elapsed_ns"]
        reviewed += n
    need(
        len(seen) == TASKS
        and reviewed == 666
        and type(close["end"]) is int
        and end < close["end"],
        "missing writer",
    )
    same(
        close,
        {
            "end": close["end"],
            "parent": sha(encode(start)),
            "chain": previous,
            "workers": TASKS,
            "observed_layers": reviewed,
            "device": False,
            "grant": False,
            "service": False,
        },
    )
    return {
        "elapsed_ns": measured,
        "wall_ns": close["end"] - start["start"],
        "chain": previous,
        "observed": reviewed,
        "workers": len(rows),
    }
