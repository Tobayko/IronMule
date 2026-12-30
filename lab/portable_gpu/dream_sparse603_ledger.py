"""Independent observer for complete narrow-route source experiments.

The observed inputs, binary, invocation order, full response and namespace
report are all mandatory. Empty layers are counted without starting workers.
This ledger cannot grant a new generation or infer elapsed GPU work.
"""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_coverage594_session as guard
from .dream_match import need
from .dream_pairs494_counters import digest, same

COLUMNS = 9584
GROUPS = 7040
COUNT = 663
ARMS = 8
LAYERS = 159
INERT = {"device": False, "service": False, "grant": False}


def lengths(shape):
    need(
        type(shape) is list
        and 1 <= len(shape) <= 12
        and all(type(q) is int and q in (1, 2) for q in shape),
        "invalid subpopulation",
    )
    words = 1024 * sum(shape) * ARMS
    return {
        "size": 12 + (1179648 + 92) * len(shape) + 2304 * sum(shape),
        "bytes": words * 4,
        "words": words,
    }


def tag(job):
    need(type(job) is int and 0 <= job < COUNT, "out of study")
    return f"physical603a{job:03}"


def ticket(job, armset, binary, at):
    need(
        type(job) is dict
        and type(at) is int
        and at > 0
        and digest(binary)
        and digest(armset),
        "uncommitted source experiment",
    )
    index = job.get("row")
    ordinal = job.get("job")
    need(
        type(index) is int
        and 0 <= index < LAYERS
        and set(job)
        == {
            "job",
            "row",
            "input",
            "count",
            "mask",
            "order",
            "shape",
            "answers",
            "bytes",
            "size",
            "words",
            "output",
        }
        and all(digest(job[k]) for k in ("input", "order", "answers", "output")),
        "missing response prediction",
    )
    shape = job["shape"]
    bill = lengths(shape)
    same([job[k] for k in bill], list(bill.values()))
    same([job["count"], job["mask"]], [len(shape), 255])
    return {
        "tag": tag(ordinal),
        "plan": sha(encode(job)),
        "binary": binary,
        "anchor": armset,
        "began": at,
        "input": job["input"],
        "device": False,
    }


def census(groups, projection, source, inputs):
    need(
        type(groups) is list
        and type(inputs) is list
        and len(groups)
        == len(source)
        == len(inputs)
        == len(projection["layers"])
        == LAYERS,
        "missing precommitted layer",
    )
    totals = Counter()
    cursor = 0
    shapes = Counter()
    unique = set()
    empty = []
    for i, parts in enumerate(groups):
        need(type(parts) is list and len(parts) <= 16, "malformed layer")
        row = projection["layers"][i]
        info = source[i]
        one, two = info["widths"][1:3]
        count = one + two
        stamp = {
            "index": i,
            "offset": cursor,
            "size": 4096 * (one + 2 * two),
            "one": one,
            "two": two,
            "packed": inputs[i]["packed"],
            "original": inputs[i]["output"],
            "selected": row["selected"],
            "answers": row["answers"],
        }
        same(row, stamp)
        need(
            info["index"] == i
            and len(parts) == (count + 11) // 12
            and all(
                digest(row[k]) for k in ("packed", "original", "selected", "answers")
            ),
            "missing signed comparison",
        )
        cursor += stamp["size"]
        if not parts:
            empty.append(i)
            need(
                row["selected"] == row["answers"] == guard.EMPTY, "work on an empty row"
            )
        hist = Counter()
        for b, part in enumerate(parts):
            job = totals["workers"]
            ticket(part, guard.EMPTY, guard.EMPTY, 1)
            same(
                [part["job"], part["row"], part["count"]],
                [job, i, min(12, count - b * 12)],
            )
            need(part["input"] not in unique, "duplicate physical input")
            unique.add(part["input"])
            hist.update(part["shape"])
            totals.update({k: part[k] for k in ("bytes", "size", "words")})
            totals["workers"] += 1
        need(hist == Counter({1: one, 2: two}), "unmatched expert widths")
        shapes.update(hist)
    need(
        shapes == Counter({1: 4496, 2: 2544})
        and shapes.total() == GROUPS
        and shapes[1] + 2 * shapes[2] == COLUMNS
        and empty == list(range(150, 159))
        and cursor == COLUMNS * 4096
        and digest(projection["data"]),
        "different physical panel",
    )
    same(projection["widths"], [shapes[1], shapes[2]])
    same(
        [projection[k] for k in ("groups", "assignments", "size", "selector")],
        [GROUPS, COLUMNS, cursor, [1, 2]],
    )
    same(
        dict(totals),
        {
            "workers": COUNT,
            "size": 8327459092,
            "bytes": cursor * 8,
            "words": cursor * 2,
        },
    )
    return {
        **dict(totals),
        "groups": GROUPS,
        "columns": COLUMNS,
        "empty": empty,
        "unique_words": cursor // 4,
        "arms": ARMS,
        "input": sha(encode(groups)),
        **INERT,
    }


def observe(job, session, claim, result, status, workers, after):
    need(
        type(claim) is dict
        and type(result) is dict
        and type(status) is bytes
        and type(after) is int
        and type(workers) is set,
        "incomplete observation",
    )
    same(claim, ticket(job, session["seed"], session["binary"], claim.get("began")))
    start = claim["began"]
    end = result.get("end")
    step = result.get("step")
    need(
        type(step) is dict
        and type(end) is int
        and after < start < end
        and type(step.get("elapsed_ns")) is int
        and 0 < step["elapsed_ns"] <= min(end - start, 120_000_000_000),
        "overlap, timeout or unknown result",
    )
    control = guard._monitor(status)
    need(control not in workers, "reused supervisor")
    fields = {
        "argv": guard.ARGS,
        "tag": claim["tag"],
        "elapsed_ns": step["elapsed_ns"],
        "status": 0,
        "children": [],
        "stdout": job["output"],
        "stderr": guard.EMPTY,
        "monitor": sha(status),
    }
    same(
        result,
        {
            "ticket": sha(encode(claim)),
            "answers": job["answers"],
            "words": job["words"],
            "step": fields,
            "end": end,
            **INERT,
        },
    )
    workers.add(control)
    return end


def prefix(names, groups):
    need(type(names) is set and len(groups) == LAYERS, "ambiguous restart")
    pending = set(names)
    seen = 0
    for i, parts in enumerate(groups):
        if not pending:
            break
        expect = {f"layer603-{i:03}.json"}
        for row in parts:
            key = tag(row["job"])
            expect.update(
                (
                    key + ".monitor",
                    "started-" + key + ".json",
                    "checked-" + key + ".json",
                )
            )
        need(expect <= pending, "interrupted batch, failed job or gap")
        pending -= expect
        seen += 1
    need(not pending, "unknown prior attempt")
    return seen


def advance(chain, claim, result):
    need(digest(chain), "invalid prefix")
    return sha(encode([chain, claim, result]))


def session(seed, binary, order, at):
    need(
        all(digest(v) for v in (seed, binary, order)) and type(at) is int and at > 0,
        "invalid genesis",
    )
    return {
        "seed": sha(encode([seed, binary, order, at])),
        "inputs": seed,
        "binary": binary,
        "order": order,
        "start": at,
        **INERT,
    }
