"""Verify the sealed post-dispatch host ledger with no model or compiler.

Raw inputs and answers stay private. The public verifier binds their
hashes to the same previous projection, selection and independent CPU
oracle. It does not recompute private numerical output or simulate CUDA.
"""

import json

from ironmule._experience_store import encode, sha

from . import dream_sparse603_ledger as ledger
from .dream_match import need
from .dream_pairs494_counters import get, same, unpack


def _vector(raw, key):
    body = unpack(raw[key], 2 << 20)
    rows = json.loads(body)
    need(
        type(rows) is list and len(rows) == ledger.LAYERS and body == encode(rows),
        "incomplete comparison table",
    )
    return rows


def _reference(raw, plans):
    witness = get(raw, "narrow599")
    need(
        set(witness)
        == {
            "method",
            "oracle",
            "source",
            "focus",
            "selector",
            "assignments",
            "groups",
            "data",
            "size",
            "widths",
            "layers",
            *ledger.INERT,
        },
        "unknown projection",
    )
    for k, file in [
        ("oracle", "reference592.json"),
        ("method", "project599.py"),
        ("source", "bound591.json"),
        ("focus", "priority596.json"),
    ]:
        need(witness[k] == sha(raw[file]), "different selection")
    same({k: witness[k] for k in ledger.INERT}, ledger.INERT)
    plan = get(raw, "base599")
    need(
        sha(raw["narrow599.json"]) == plan["inputs"]
        and plan["cache"] == witness["data"],
        "different answer commitment",
    )
    prior = get(raw, "reference592")
    rows = []
    for i in range(3):
        part = get(raw, "layer592-" + str(i))
        need(
            sha(encode(part)) == prior["receipts"][i] and part["layer"] == i,
            "wrong reference slab",
        )
        rows.append(part["proof"]["inputs"])
    need(
        all(len(v) == 53 for v in rows) and prior["fused_words"] == 87220224,
        "incomplete reference coverage",
    )
    source = get(raw, "bound591")
    need(
        sha(encode(source["records"])) == source["order"]
        and get(raw, "priority596")["target"] == [1, 2],
        "different eligibility or order",
    )
    inputs = [record for group in zip(*rows, strict=True) for record in group]
    scope = ledger.census(plans, witness, source["records"], inputs)
    return scope, witness


def audit(raw):
    plans = _vector(raw, "expected603.z")
    results = _vector(raw, "receipts604.z")
    layers = _vector(raw, "layers604.z")
    before = get(raw, "before603")
    scope, witness = _reference(raw, plans)
    baseline = get(raw, "base599")
    host = get(raw, "built600-original")
    proof = get(raw, "closed600")
    need(
        proof["steps"]["original"] == sha(encode(host))
        and host["executed"] is False
        and host["input"] == get(raw, "decision600")["code"]["original"],
        "not the same CPU executable",
    )
    need(
        all(
            sha(raw[name]) == h for name, h in before["pins"].items() if "/" not in name
        ),
        "observer changed",
    )
    same(
        before["summary"],
        {
            "proof": scope,
            "signature": sha(encode(before["pins"])),
            "base": baseline["lesson"],
            "selection": baseline["inputs"],
            "operands": baseline["cache"],
            "binary": host["binary"],
            "guard": sha(raw["direct251.py"]),
            "control": sha(raw["checked601.json"]),
            "references": [sha(raw["layer592-" + str(j) + ".json"]) for j in range(3)],
            **ledger.INERT,
        },
    )
    current = get(raw, "session603")
    same(
        current,
        ledger.session(
            sha(raw["before603.json"]), host["binary"], scope["input"], current["start"]
        ),
    )
    need(
        before["binary"] == host["binary"]
        and before["stamp"] == scope["input"]
        and type(before["start"]) is type(before["end"]) is int
        and proof["t"] < before["start"] < before["end"] < current["start"],
        "unsealed or retrospective forecast",
    )
    state = sha(encode(current))
    after = current["start"]
    workers = set()
    total = 0
    elapsed = 0
    for i, (tasks, observed, row) in enumerate(
        zip(plans, results, layers, strict=True)
    ):
        need(
            type(observed) is list and len(tasks) == len(observed),
            "missing host response",
        )
        latency = words = 0
        for job, record in zip(tasks, observed, strict=True):
            need(
                type(record) is list and len(record) == 3 and type(record[2]) is str,
                "bad ticket tuple",
            )
            ticket, receipt, status = record
            after = ledger.observe(
                job, current, ticket, receipt, status.encode("ascii"), workers, after
            )
            words += receipt["words"]
            latency += receipt["step"]["elapsed_ns"]
            state = ledger.advance(state, ticket, receipt)
        same(
            row,
            dict(
                index=i,
                end=after,
                workers=len(tasks),
                elapsed_ns=latency,
                words=words,
                order=state,
                ref=witness["layers"][i]["answers"],
                programs=sha(encode(tasks)),
                receipts=sha(encode(observed)),
                **ledger.INERT,
            ),
        )
        total += words
        elapsed += latency
    end = get(raw, "final603")
    need(
        type(end["end"]) is int
        and end["end"] > after
        and 0 < elapsed <= after - current["start"]
        and len(workers) == scope["workers"] == 663
        and total == 78512128 == scope["words"],
        "incomplete run",
    )
    same(
        end,
        dict(
            start=current["start"],
            last=after,
            end=end["end"],
            chain=state,
            pid_count=len(workers),
            layers=len(results),
            ledger=sha(encode(results)),
            session=sha(encode(current)),
            **ledger.INERT,
        ),
    )
    return dict(
        scope=scope,
        chain=state,
        comparisons=total,
        receipt=end["ledger"],
        worker_ns=elapsed,
        wall_ns=end["end"] - current["start"],
        backend="cpu_source_observer",
        generation=None,
        latency_gain=None,
        training_labels=0,
        **ledger.INERT,
    )
