"""Independently reopen the complete new CPU trial without a runtime or model."""

import json
from collections import Counter

from ironmule import expert_tiles
from ironmule._experience_store import encode, sha

from . import dream_holdout677_batch as batch
from . import dream_holdout678_journal as session
from . import dream_transcript671_benchmark as benchmark
from .dream_match import need
from .dream_pairs494_counters import digest, get, same, unpack

witness = batch.witness
fingerprint = witness.commitment


def histogram(h):
    """JSON array to immutable validated counts. No casts of values or keys."""
    need(type(h) is list, "expected histogram array")
    result = tuple(h)
    expert_tiles.size(result)
    return result


def recover(h, row, jobs):
    return batch.reconstruct(histogram(h), row, jobs)


def full_panel(raw, stamps, reference):
    """Cross the JSON boundary explicitly before calling the frozen geometry."""

    result = batch.ordering(stamps)
    need(
        sha(raw["decision663.json"]) == batch.SUMMARY
        and sha(raw["start676.json"]) == batch.SOURCE
        and sha(raw["direct251.py"]) == batch.GUARD,
        "wrong campaign",
    )
    rows = batch.decode(raw["expected663.z"], batch.ORDER)
    maps = get(raw, "maps661")
    keys = []
    for stamp, row, origin in zip(stamps, rows, reference, strict=True):
        same(stamp["proof"], batch.signature(row, origin))
        rec = row["identity"]
        h = maps[rec["call"]]["blocks"][rec["segment"]][rec["layer"]]
        identity = recover(h, row, stamp["jobs"])
        same(identity, stamp["carry"])
        keys.append(identity)
    return result | {"carries": witness.commitment(keys), "population": batch.ORDER}


RESERVATION = "33a305460a3360ec3482fc08a5e9dfd30191e7708dd901ba0bd48075f6bab76f"
INTERRUPTED = "1d9da01c373bc9545143d080e1885e441faf349d19335bfdcdb36fd98b5d2fc9"
ORIGINALS = {
    "initial679.original": "00377d4c929ad88309066aa85171bf4840a0f30c35bd0015b03ba2daa660aaa4",
    "check677.original": "02aafe4a437ea4440cdfd73899d16a4324872bd4923476535cb0f9ff47b8ef3e",
    "gate678.original": "1350b5406d9a42a80b79e82bb5aaeb417e0be666de1428f11bbb5afb11e11fd7",
    "run678.original": "d4d8adf46bd6871d6df231722f6ec995169a70fa8e572120612cd7acddf8d4c0",
    "before677.json": RESERVATION,
    "prepare677.err": INTERRUPTED,
}
REPAIR = {
    "restart677.py",
    "repair677.md",
    "pre679.py",
    "pre679.log",
    "test677b.log",
    "tests/engine/test_holdout679_replay.py",
    "lab/portable_gpu/dream_holdout679_replay.py",
    *ORIGINALS,
}


def revision(raw, pre, draft):
    record = draft["repair"]
    benchmark.pins(raw, record)
    need(
        set(record) == REPAIR
        and ORIGINALS.items() <= record.items()
        and b"2 passed" in raw["test677b.log"]
        and b"9 3009 4ac28f1e8b4ad0e99d6cbd91a8caaa8816cebfd2ce5abb50f49c759aa0add0d1"
        in raw["pre679.log"]
        and type(draft["restart"]) is int
        and type(draft["resumed_wall_ns"]) is int
        and pre["start"] < draft["restart"]
        and draft["resumed_wall_ns"] > 0
        and draft["restart"] + draft["resumed_wall_ns"]
        == pre["start"] + draft["wall_ns"],
        "invalid recovery provenance",
    )


def proposal(raw):
    """Check all submitted layer records against independent token-order hashes."""
    pre = get(raw, "before677")
    draft = get(raw, "forecast677")
    benchmark.pins(raw, pre["pins"])
    revision(raw, pre, draft)
    benchmark.no_rights(pre, draft)
    costs, signatures = witness.verify(raw)
    same(pre["basis"], costs)
    need(
        pre["activations"] == fingerprint(signatures)
        and pre["performance"] is draft["performance"] is None
        and get(raw, "reference676")["end"] < pre["start"]
        and draft["prior"] == fingerprint(pre)
        and all(type(draft[k]) is int and draft[k] > 0 for k in ("wall_ns", "cpu_ns")),
        "unrecognized assignment",
    )
    names = [f"book677-{i:03}.z" for i in range(batch.LAYERS)]
    segments = draft["segments"]
    same(sorted(segments), names)
    benchmark.pins(raw, segments)
    stamps = []
    for name in names:
        block = unpack(raw[name], 1 << 20)
        doc = json.loads(block)
        need(encode(doc) == block, "changed plan encoding")
        stamps.append(doc)
    inventory = full_panel(raw, stamps, signatures)
    same(inventory, draft["inventory"])
    return stamps, inventory


def preflight(raw):
    stamps, inventory = proposal(raw)
    draft = get(raw, "forecast677")
    checks = get(raw, "checked677")
    benchmark.no_rights(checks)
    benchmark.pins(raw, checks["pins"])
    need(
        checks["source"] == fingerprint(draft)
        and checks["verified"] == fingerprint(inventory)
        and checks["performance"] is None
        and get(raw, "before677")["start"] + draft["wall_ns"]
        < checks["start"]
        < checks["end"],
        "unbound preflight",
    )
    same(checks["legal"], batch.LAYERS + 1)
    n = batch.TRIALS + 2 * batch.LAYERS
    same(
        checks["refused"],
        {
            "absent": n,
            "replaced": n,
            "unknown": batch.LAYERS + 1,
            "partial": n - batch.LAYERS,
            "moved_layer": batch.LAYERS,
            "moved_command": batch.TRIALS,
            "shuffled": batch.LAYERS,
        },
    )
    previous = get(raw, "ready653")
    benchmark.no_rights(previous)
    same(previous["views"], batch.IMAGES)
    same(previous["binary"], batch.CPU)
    same(get(raw, "before649")["images"]["trial"], batch.IMAGES)
    same(get(raw, "built648")["binary"], batch.CPU)
    need(
        sha(raw["direct251.py"]) == batch.GUARD
        and sha(unpack(raw["templates649.z"])) == batch.CHARGES
        and all(
            sha(unpack(raw["page647-" + k + ".z"])) == v
            for k, v in batch.IMAGES.items()
        ),
        "unbound reader",
    )
    return stamps, inventory


def admit(raw):
    stamps, inventory = preflight(raw)
    gate = get(raw, "gate678")
    ready = get(raw, "ready678")
    benchmark.no_rights(gate, ready)
    benchmark.pins(raw, gate["pins"])
    benchmark.pins(raw, gate["basis"])
    need(
        gate["pins"].items() <= gate["basis"].items()
        and get(raw, "forecast677")["segments"].items() <= gate["basis"].items(),
        "orphaned reservation",
    )
    need(
        gate["checked"] == fingerprint(get(raw, "checked677"))
        and gate["forecast"] == fingerprint(get(raw, "forecast677"))
        and gate["guard"] == batch.GUARD == sha(raw["direct251.py"])
        and gate["study"] == batch.STUDY
        and gate["performance"] is None
        and gate["binary"] == batch.CPU
        and gate["parent"] == get(raw, "witness654")["observed"]["chain"]
        and gate["verified"] == sha(raw["mutate654.json"])
        and gate["capture"] == sha(raw["response664.json"])
        and get(raw, "checked677")["end"] < ready["start"]
        and digest(gate["domain"]),
        "wrong reader identity",
    )
    same(gate["views"], batch.IMAGES)
    same(gate["inventory"], inventory)
    same(ready, session.session(fingerprint(gate), gate["domain"], ready["start"]))
    need(
        inventory["total"]
        == {
            "groups": 34374,
            "ctas": 295272,
            "words": 69574656,
            "size": 17322428208,
            "bytes": 5081780064,
        }
        and inventory["kinds"] == {"single": 1919, "fold": 838, "pair": 252},
        "mismatched independent forecast",
    )
    return ready, stamps, inventory


def versions(raw, i):
    block = unpack(raw[f"rows679-{i:03}.z"], 1 << 20)
    record = json.loads(block)
    need(
        type(record) is list and len(record) == 3 and encode(record) == block,
        "wrong receipt encoding",
    )
    data, seal, monitors = record
    need(
        type(data) is str
        and data.isascii()
        and type(monitors) is list
        and all(type(x) is str and x.isascii() for x in monitors),
        "unusable layer",
    )
    return data.encode("ascii"), seal, [x.encode("ascii") for x in monitors]


def observe(raw, ready, stamps, inventory):
    same(get(raw, "session678"), ready)
    state = ready["seed"], ready["start"], set()
    costs = Counter()
    receipts = []
    kinds = Counter()
    records = []
    for i, stamp in enumerate(stamps):
        data, marker, monitors = versions(raw, i)
        state = session.layer(stamp, ready, *state, data, marker, monitors)
        receipts.append(state[0])
        events = session.events(data, len(stamp["jobs"]))
        records.append(marker["response"])
        costs["worker_ns"] += marker["elapsed_ns"]
        costs["words"] += marker["words"]
        costs["jobs"] += marker["children"]
        if i < 3:
            costs["pair55_words"] += marker["words"]
        for j, job in enumerate(stamp["jobs"]):
            kinds[job["kind"]] += events[2 * j + 2]["step"]["elapsed_ns"]
            costs["ctas"] += job["ctas"]
            costs["in_bytes"] += job["size"]
            costs["out_bytes"] += job["bytes"]
            costs["groups"] += len(job["widths"])
    order, clock, workers = state
    finish = get(raw, "complete678")
    end = finish["end"]
    total = inventory["total"]
    need(
        type(end) is int
        and end > clock
        and 0 < costs["worker_ns"] == sum(kinds.values()) < end - ready["start"]
        and len(workers) == costs["jobs"] == inventory["jobs"] == batch.TRIALS
        and len(stamps) == batch.LAYERS
        and costs["ctas"] == total["ctas"] == batch.WAVES
        and costs["groups"] == total["groups"] == batch.GROUPS
        and costs["words"] == total["words"] == witness.WORDS
        and costs["pair55_words"] == 3 * 110 * 8 * 1024
        and costs["in_bytes"] == total["size"]
        and costs["out_bytes"] == total["bytes"],
        "incomplete verification",
    )
    same(
        finish,
        dict(
            start=ready["start"],
            end=end,
            session=fingerprint(ready),
            inputs=fingerprint(stamps),
            result=order,
            inventory=inventory,
            **session.SHADOW,
        ),
    )
    return dict(
        counts=dict(costs),
        per_worker_kind_ns=dict(kinds),
        wall_ns=end - ready["start"],
        chain=order,
        receipts=fingerprint(receipts),
        outputs=fingerprint(records),
        timing_scope="isolated_cpu_worker",
        g2=False,
        performance=None,
        **session.SHADOW,
    )
