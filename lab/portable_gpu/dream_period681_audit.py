"""Audit one reversible layout trial without accepting any device capability."""

import re
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_coverage594_session as machine
from . import dream_period681_host as native
from .dream_match import need
from .dream_pairs494_counters import digest, same

FRONT = 4 * (native.STEPS + 1)
TOTAL = FRONT + 26
EMPTY = sha(b"")


def identity(value):
    return sha(encode(value))


def assembly(code, pair):
    """The object has one global input/output region. No second plane buffer."""
    need(
        type(code) is bytes and 0 < len(code) < 1 << 20 and code.isascii(),
        "invalid assembly",
    )
    buffers = re.findall(
        rb"^\s*\.comm\s+([^\s,]+),\s*(\d+),\s*(\d+)\s*$", code, re.MULTILINE
    )
    need(
        buffers == [(b"_ZL3src", b"7077888", b"128")]
        and b"__ubsan_handle" in code
        and b"_ZL3dst" not in code,
        "invalid backing store",
    )
    names = [
        native.program.label(layout, rev).encode()
        for layout, rev in native.product(pair, (False, True))
    ]
    need(
        len(set(names)) == 4
        and all(
            len(re.findall(rb"^\S*" + label + rb"Ph:$", code, re.MULTILINE)) == 1
            for label in names
        ),
        "missing transform",
    )
    return [label.decode("ascii") for label in names]


def order(pair):
    tags = []
    for group in range(native.STEPS + 1):
        for i in range(4):
            j = (group + i) % 4
            tags.append(f"cycle681p{group:03}x{j // 2}r{j % 2}")
    for i in range(2):
        tags.extend(
            f"cycle681negative{i}x{k}"
            for k in [
                "short",
                "extra",
                "version",
                "signature",
                "trailing",
                "reverse",
                "empty",
                "over",
                "endian",
                "rows",
                "depth",
                "unit",
                "width",
            ]
        )
    need(len(set(tags)) == TOTAL and len(pair) == 2, "invalid allocation")
    return tags


def verify_program(draft, pair, banks):
    need(
        type(banks) is list
        and len(banks) == 3
        and all(set(b) == {str(i) for i in range(256)} for b in banks)
        and all(
            type(p) is list and len(p) == 2 and all(map(digest, p))
            for b in banks
            for p in b.values()
        )
        and len({h for b in banks for p in b.values() for h in p}) == native.WORDS,
        "invalid bank assignment",
    )
    manifest = draft["manifest"]
    jobs = manifest["schedule"]
    tags = order(pair)
    same(tags, manifest["order"])
    same(draft["decisions"], [p.wire() for p in pair])
    same(
        draft["transforms"],
        [
            native.program.compile_moves(p, back)[1]
            for p, back in native.product(pair, (False, True))
        ],
    )
    need(
        set(jobs) == set(tags)
        and draft["source"] == manifest["program"] == sha(native.emit(pair))
        and draft["profiles"] == identity(banks)
        and digest(draft["concatenated"]),
        "invalid source binding",
    )
    synthetic = {}
    for tag, q, r in native.jobs(pair, native.old.synthetic(), -1):
        synthetic[tag] = native.signature(q, r)
    for tag, q, r in native.adversaries(pair):
        synthetic[tag] = native.signature(q, r)
    for tag, receipt in synthetic.items():
        same(jobs[tag], receipt)
    raw = set()
    converted = set()
    for group in range(native.STEPS + 1):
        packed = []
        for i in (0, 1):
            prefix = f"cycle681p{group:03}x{i}r"
            for op in (0, 1):
                job = jobs[prefix + str(op)]
                same(
                    job,
                    {
                        "inputs": job["inputs"],
                        "output": job["output"],
                        "size": native.old.SIZE + 128,
                        "bytes": native.old.SIZE,
                    },
                )
                need(
                    digest(job["inputs"]) and digest(job["output"]),
                    "invalid content reference",
                )
            raw.add(jobs[prefix + "1"]["output"])
            packed.append(jobs[prefix + "0"]["output"])
        need(
            len(raw) == group + 1
            and jobs[f"cycle681p{group:03}x0r1"]["output"]
            == jobs[f"cycle681p{group:03}x1r1"]["output"],
            "inconsistent original",
        )
        converted.update(packed)
    need(
        len(converted) == 2 * (native.STEPS + 1)
        and not raw & converted
        and len({j["inputs"] for j in jobs.values()}) == TOTAL,
        "duplicate cycle",
    )
    return tags


def authorize(tag, n, task, program, chain, t):
    return dict(
        tag=tag,
        ordinal=n,
        task=task,
        program=program,
        parent=chain,
        t=t,
        **native.SHADOW,
    )


def isolated(tag, args, out, step, status, spent):
    need(
        type(step) is dict
        and type(status) is bytes
        and type(step.get("elapsed_ns")) is int
        and step["elapsed_ns"] > 0,
        "broken timing",
    )
    pid = machine._monitor(status)
    need(pid not in spent and digest(out), "duplicate or damaged run")
    same(
        step,
        {
            "argv": identity(args),
            "tag": tag,
            "elapsed_ns": step["elapsed_ns"],
            "status": 0,
            "children": [],
            "stderr": EMPTY,
            "stdout": out,
            "monitor": sha(status),
        },
    )
    return pid


def observe(tag, n, task, binary, chain, previous, spent, claim, result, status):
    need(
        type(claim) is dict
        and type(result) is dict
        and type(claim.get("t")) is int
        and type(result.get("t")) is int
        and chain != binary
        and all(map(digest, (binary, chain)))
        and claim["t"] > previous
        and type(result.get("step")) is dict,
        "invalid clock or linkage",
    )
    same(claim, authorize(tag, n, task, binary, chain, claim["t"]))
    step = result["step"]
    pid = isolated(tag, ["/bin198/host"], task["output"], step, status, spent)
    same(
        result,
        {
            "approval": identity(claim),
            "step": step,
            "match": True,
            "size": task["bytes"],
            "t": result["t"],
        },
    )
    need(result["t"] >= claim["t"] + step["elapsed_ns"], "implausible timing")
    return pid, identity([chain, claim, result]), result["t"]


def examine(draft, compiled, trial, count, saved, program_pids):
    tags = draft["manifest"]["order"]
    same(
        trial,
        dict(
            compiled=identity(compiled),
            draft=identity(draft),
            start=trial["start"],
            **native.SHADOW,
        ),
    )
    need(
        type(trial["start"]) is int
        and type(count["end"]) is int
        and trial["start"] > compiled["end"]
        and len(tags) == TOTAL
        and set(tags) == set(saved)
        and len(program_pids) == 3,
        "broken experiment",
    )
    costs = Counter()
    spent = set(program_pids)
    last = trial["start"]
    chain = identity(trial)
    for n, tag in enumerate(tags):
        task = draft["manifest"]["schedule"][tag]
        a, b, receipt = saved[tag]
        need(type(receipt) is str and receipt.isascii(), "broken monitor")
        pid, chain, last = observe(
            tag,
            n,
            task,
            compiled["binary"],
            chain,
            last,
            spent,
            a,
            b,
            receipt.encode("ascii"),
        )
        spent.add(pid)
        costs["worker_ns"] += b["step"]["elapsed_ns"]
        costs["input"] += task["size"]
        costs["output"] += task["bytes"]
        if n < FRONT:
            costs["bytes"] += task["bytes"]
            costs["positions" if n < 4 else "observed"] += native.LIMIT
            costs["inverse" if tag.endswith("r1") else "forward"] += native.LIMIT
        else:
            costs["rejected"] += 1
    same(
        count,
        dict(
            origin=identity(trial),
            end=count["end"],
            count=TOTAL,
            chain=chain,
            **native.SHADOW,
        ),
    )
    need(
        last < count["end"]
        and len(spent) == TOTAL + 3
        and 0 < costs["worker_ns"] < count["end"] - trial["start"]
        and costs["bytes"] == 3652190208
        and costs["rejected"] == 26
        and costs["positions"] == 48
        and costs["observed"] == 6144
        and costs["forward"] == costs["inverse"] == 3096,
        "wrong coverage",
    )
    return dict(
        cost=dict(costs),
        wall_ns=count["end"] - trial["start"],
        chain=chain,
        binary=compiled["binary"],
        transcript=identity(saved),
        compiler_ns=sum(v["elapsed_ns"] for v in compiled["stages"]),
        distinct_planes=1548,
        actual_planes=1536,
        **native.SHADOW,
    )
