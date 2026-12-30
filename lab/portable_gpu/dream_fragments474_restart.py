"""Verify the frozen prefix, the one interrupted start and both boot intervals."""

import json
from pathlib import Path

from ironmule import trial_resumption as local
from ironmule._experience_store import encode, sha

from . import dream_fragments474_end as previous
from .dream_match import need

proof, controls, old, gen, result = (
    previous.proof,
    previous.controls,
    previous.old,
    previous.gen,
    previous.result,
)
cases, observation, extension, recovery = (
    previous.cases,
    previous.observation,
    previous.extension,
    previous.recovery,
)
same, get = previous.same, previous.get
SITES, EXE, OUT, LENGTH = previous.SITES, previous.EXE, previous.OUT, previous.LENGTH
ROOT = "006f9cb312fa54c2923b744e3c9174ea2fbb5c0d1406b4bce8409ec826190356"
BREAK = "partwj16p40"
N = 62
USE = ("arm", "code", "freeze", "index", "mode", "start", "tag")
END = (*USE, "end", "worker", "size")


def parts(row, keys):
    return {k: row[k] for k in keys}


def completed(row):
    return local.Completed(
        row["tag"],
        row["start"],
        row["end"],
        row["worker"]["elapsed_ns"],
        sha(encode(row)),
    )


def preceding(docs):
    old_rows = docs["steps"][:N]
    files = {}

    def add(name, row):
        need(name not in files, "duplicate old record")
        files[name] = sha(encode(row) + b"\n")

    for item in ("freeze", "amendment", "framing"):
        add(item + ".json", docs[item])
    for row in old_rows:
        name = row["tag"]
        add("use-" + name + ".json", parts(row, USE))
        add("reply-" + name + ".json", parts(row, END))
        if row["mode"] != "output":
            add("view-" + name + ".json", row)
        files[name + ".monitor"] = sha(docs["monitors"][name].encode("ascii"))
    add("use-" + BREAK + ".json", docs["pending"])
    need(len(files) == 251 and sha(encode(files)) == ROOT, "changed interrupted run")


def anchor(raw, docs, order):
    preceding(docs)
    f = docs["pending"]
    need(
        f["tag"] == BREAK == order[N][0]
        and f["code"] == sha(order[N][3])
        and f["freeze"] == sha(encode(docs["framing"])),
        "unbound interrupted start",
    )
    need(
        sha(raw["boot474.md"])
        == "ab97c0bff890ed723f30fd8c21b3878fdd96a0c0e2c3da9cfcd292071360cfc7"
        and sha(raw["resume474b.py"])
        == "240f78df5390c1f9c7ee679217032c3c6d9f665b7bfb9375640142d3e9326571"
        and sha(Path(previous.__file__).read_bytes())
        == "0f4b17e061228ad3464696cef31b0351c2b0416a2834a022a53c0bef0da66fa6",
        "changed restart proof",
    )
    replay = local.resume_local(
        tuple(row[0] for row in order),
        tuple(completed(x) for x in docs["steps"][:N]),
        pending=BREAK,
        started_ns=f["start"],
        source=sha(encode(docs["freeze"])),
        anchor=ROOT,
        terminated=True,
    )
    spec = {
        "prefix": ROOT,
        "binding": replay.binding,
        "runner": sha(raw["resume474c.py"]),
        "verifier": sha(Path(__file__).read_bytes()),
        "protocol": sha(raw["boot474.md"]),
        "controller": sha(Path(local.__file__).read_bytes()),
        "restoration": sha(raw["restoration474.json"]),
        "pending": BREAK,
        "remaining": list(replay.remaining),
        "device": False,
    }
    return replay, spec


def bound(raw, docs, prefix_only):
    need(type(docs) is dict, "invalid receipt table")
    programs, negative, desc = old.plan(raw)
    freeze = docs["freeze"]
    same(freeze["design"], desc)
    last = get(raw, "attest473")["last"]
    need(proof.index(freeze["t"]) and last < freeze["t"], "overlapping studies")
    ledger = controls.Ledger(
        {k + ".monitor": v.encode("ascii") for k, v in docs["monitors"].items()}
    )
    steps = docs["steps"]
    need(len(steps) >= 10 and steps[9]["tag"] == "negoutput", "lost first failure")
    negative, change = extension(raw, freeze, programs, negative, steps[0], steps[9])
    amend = docs["amendment"]
    same(amend["change"], change)
    need(
        proof.index(amend["time"])
        and steps[9]["end"] < amend["time"] < steps[10]["start"],
        "unbound restart",
    )
    stream = docs["framing"]
    same(stream["change"], recovery(raw, amend, steps[16]))
    need(
        proof.index(stream["time"])
        and steps[16]["end"] < stream["time"] < steps[17]["start"],
        "unbound restart",
    )
    order = list(cases(programs, negative))
    reps = desc["representatives"]
    distinct = len(set(reps.values()))
    expected = 18 + 4 * distinct
    need(
        len(order) == expected and len(steps) == (N if prefix_only else expected),
        "missing check",
    )
    return programs, negative, desc, freeze, amend, stream, order, ledger


def verify(raw, docs, *, prefix_only=False):
    programs, negative, desc, freeze, amend, stream, order, ledger = bound(
        raw, docs, prefix_only
    )
    steps = docs["steps"]
    reps = desc["representatives"]
    distinct = len(set(reps.values()))
    expected = N if prefix_only else 18 + 4 * distinct
    checkpoint, commit = anchor(raw, docs, order)
    fixed = sha(encode(freeze))
    if not prefix_only:
        same(commit, docs["restart"]["spec"])
        repair = local.finish_local(
            checkpoint,
            tuple(completed(row) for row in steps[N:]),
            from_ns=docs["restart"]["time"],
        )
    markers = {}
    losses = {}
    observed = {k: [] for k in gen.ARMS}
    last = freeze["t"]
    for entry, (tag, arm, index, code, mode) in zip(
        steps, order[:expected], strict=True
    ):
        if tag == BREAK:
            last = docs["restart"]["time"]
            fixed = sha(encode(docs["restart"]))
        if tag == "negrounding":
            fixed = sha(encode(amend))
        if tag == "negactive1344":
            fixed = sha(encode(stream))
        args = [EXE, str(index)] + (["probe"] if mode else [])
        job = entry["worker"]
        same(
            [tag, arm, index, sha(code), mode, fixed],
            [entry[k] for k in ("tag", "arm", "index", "code", "mode", "freeze")],
        )
        need(
            proof.digest(job["stdout"])
            and type(entry["size"]) is int
            and entry["size"] > 0,
            "missing result",
        )
        duration = ledger.accept(job, tag, args, job["stdout"])
        need(
            last < entry["start"]
            and proof.index(entry["end"])
            and entry["start"] + duration <= entry["end"],
            "clock overlap",
        )
        last = entry["end"]
        verdict = observation(entry, desc["reference"], programs[arm], arm, index, mode)
        if mode is None:
            observed[arm].append(verdict)
        elif mode == "output":
            need(
                verdict["inactive"] and job["stdout"] == steps[0]["worker"]["stdout"],
                "lost missed control",
            )
        elif mode:
            if mode != "drain" and not mode.startswith("active"):
                same(verdict["error"], negative[mode][1]["reason"])
            if mode in ("cross", "rounding"):
                same(verdict["counters"], markers[arm]["counters"])
                same(verdict["mask"], markers[arm]["mask"])
            losses[mode] = verdict
        else:
            markers[arm] = verdict
    need(
        len(ledger.elapsed) == len(ledger.workers) == expected
        and set(ledger.monitors) == set(ledger.elapsed)
        and len(losses) == 13
        and len(markers) == 4,
        "duplicate or missing record",
    )
    if prefix_only:
        return commit
    need(
        sum(ledger.elapsed.values()) == repair["known_elapsed_ns"], "duration mismatch"
    )
    items = {}
    for arm, owner in reps.items():
        need(arm == owner or not observed[arm], "repeated alias")
        values = observed[owner]
        total = sum(v["values"] for v in values)
        need(len(values) == 4 and total == 835584, "challenge coverage")
        items[arm] = {
            "values": total,
            "parts": len(values),
            "owner": owner,
            "instructions": len(programs[arm].ops),
            "registers": programs[arm].registers,
            "counters": {
                k: sum(v["counters"][k] for v in values) for k in result.COUNTERS
            },
            "masks": [v["mask"] for v in values],
            "activity": [v["activity"]["visited"] for v in values],
        }
    return {
        "programs": items,
        "negative": losses,
        "missed_negative": {"pc": 1125, "observed": OUT, "active": False},
        "new_controls": list(SITES),
        "boot": repair,
        "attempts_started": expected + 1,
        "boot_receipts": N,
        "resume_receipts": [10, 17],
        "checked_partial_bytes": 2 * LENGTH,
        "original_workers_resumed": 68,
        "repeated_successes": 0,
        "markers": len(markers),
        "workers": len(ledger.workers),
        "elapsed": sum(ledger.elapsed.values()),
        "last": last,
        "distinct": distinct,
        "parts": 4 * distinct,
        "values": sum(items[k]["values"] for k in set(reps.values())),
        "including_reuse": sum(v["values"] for v in items.values()),
        "syntax_faults": 6 * len(items),
        "device": False,
        "adopt": False,
        "g2": False,
        "activation_checked": False,
    }


def replay(raw):
    buf = proof.text(raw["attest474.z"], 2 << 20)
    docs = json.loads(buf)
    need(encode(docs) == buf, "noncanonical receipts")
    return verify(raw, docs)
