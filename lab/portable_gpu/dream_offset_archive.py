"""Verify predeclared cold service receipts without importing the worker."""

from datetime import datetime
from pathlib import Path

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_dense_archive as prior
from . import dream_offset_ledger as ledger
from . import dream_serving332 as archive
from .dream_match import need

check = ledger.audit.check
same = check.same
MIX = (31, 55, 26, 30, 55, 31, 27, 30, 31, 55, 26, 35, 30, 55, 31, 55)
UNSEEN = (31, 19, 59, 46, 57, 38, 33, 38, 31, 22, 59, 46, 24, 52, 21, 59)
FOUR = (73, 41, 73, 28)
CASES = (
    ((55, 55), 2, 0, 0),
    ((55, 26), 2, 0, 1),
    ((26, 55), 2, 0, 1),
    ((149, 149), 2, 0, 2),
    ((26, 26), 2, 0, 3),
    ((55, 26, 55, 26), 4, 0, 4),
    ((55, 26, 31, 55, 35, 26, 31, 55), 8, 0, 5),
    (MIX, 16, 0, 6),
    (MIX, 7, 30, 6),
    (MIX, 10, 47, 6),
    (MIX, 2, 76, 6),
    (UNSEEN, 16, 0, 7),
    (UNSEEN, 5, 53, 7),
    (UNSEEN, 9, 91, 7),
    (FOUR, 4, 0, 8),
    (FOUR, 2, 61, 8),
    ((43, 88), 2, 0, 9),
    ((88, 43), 2, 0, 9),
    ((55, 55), 2, 0, 10),
    ((68, 68, 29, 53, 79, 79, 53, 24), 8, 0, 11),
)
PARTS = (
    (0, 1, 2, 3, 4),
    (5, 6),
    (7,),
    (8,),
    (9,),
    (10,),
    (11,),
    (12,),
    (13,),
    (14, 15, 16, 17, 18),
    (19,),
)
BINARY = {"stock": check.STOCK, "parent": check.RELEASE, "timed": check.RELEASE}
WORKER = "lab.portable_gpu.dream_offset_worker"
IDENTICAL = ("A", "B", "AA", "B", "A", "AA")
ANSWER = ("tokens", "events", "logits", "by_client", "answers", "distributions")
SCOPE = "cpu_excerpt_identical_engine_negative_control"
WRITES = dict.fromkeys(
    (
        "adopt",
        "train",
        "g2",
        "launch",
        "cause_confirmed",
        "apply_threshold",
        "candidate",
    ),
    False,
)


def sequence(timed, revision=398):
    for stage in BINARY:
        if stage == "timed" and not timed:
            break
        for i in range(len(PARTS)):
            yield stage, i, f"wave{revision}-{stage}-{i}"


def panel(doc, stage, index, plan, baseline, parent):
    same(sorted(doc), sorted(("stage", "index", "groups", "identity", "rss_kib")))
    same([doc["stage"], doc["index"]], [stage, index])
    same(doc["identity"], check.identity("stock" if stage == "stock" else "timed"))
    need(
        type(doc["rss_kib"]) is int
        and 2_500_000 < doc["rss_kib"] <= 8 * 1024**2
        and type(doc["groups"]) is list
        and len(doc["groups"]) == len(PARTS[index]),
        "wrong footprint or panel",
    )
    previous = 0
    values = []
    for group, i in zip(doc["groups"], PARTS[index], strict=True):
        sizes, initial, ms, family = CASES[i]
        lag = ms * 1_000_000
        same(
            sorted(group),
            sorted(
                (
                    "case",
                    "family",
                    "sizes",
                    "initial",
                    "lag",
                    "inputs",
                    "text_digest",
                    "preparation",
                    "tokenization",
                    "records",
                )
            ),
        )
        same(
            [
                group[k]
                for k in ("case", "sizes", "initial", "lag", "family", "text_digest")
            ],
            [i, list(sizes), initial, lag, family, plan["texts"][i]],
        )
        inputs = group["inputs"]
        need(type(inputs) is list and len(inputs) == len(sizes), "inputs")
        for size, j in zip(sizes, inputs, strict=True):
            same(sorted(j), ["length", "prompt"])
            same(size, j["length"])
            need(
                type(j["prompt"]) is str and DIGEST.fullmatch(j["prompt"]),
                "prompt hash",
            )
        need(len({entry["prompt"] for entry in inputs}) == len(sizes), "reused prompt")
        check.vector(group["preparation"], 2)
        check.vector(group["tokenization"], 2)
        a, b = group["preparation"]
        t, u = group["tokenization"]
        need(previous < a <= t < u <= b, "preparation")
        previous = b
        need(
            type(group["records"]) is list
            and len(group["records"]) == (6 if stage == "timed" else 1),
            "missing sham controls",
        )
        timed = []
        for row in group["records"]:
            measure = ledger.account(row, sizes, initial, lag, stage != "stock")
            need(previous < row["run"][0], "overlapping engine times")
            previous = row["run"][1]
            answer = {k: row[k] for k in ANSWER}
            receipt = {"inputs": inputs, "answer": answer}
            if stage == "stock":
                need(i not in baseline, "reused stock")
                baseline[i] = receipt
            else:
                same(receipt, baseline[i])
                if stage == "parent":
                    need(i not in parent, "reused preflight")
                    parent[i] = measure["packets"]
                else:
                    same(measure["packets"], parent[i])
            timed.append(measure)
        values.append(
            {
                "case": i,
                "preparation_ns": b - a,
                "tokenization_ns": u - t,
                "rows": timed,
            }
        )
    return values


def _inputs(baseline):
    same(sorted(baseline), list(range(len(CASES))))
    unique = set()
    by_family = {}
    for i, (_, _, _, family) in enumerate(CASES):
        row = baseline[i]
        keys = [k["prompt"] for k in row["inputs"]]
        if i in (2, 17):
            keys.reverse()
        if family in by_family:
            same(by_family[family], keys)
        else:
            need(unique.isdisjoint(keys), "overlap across families")
            unique.update(keys)
            by_family[family] = keys
    return len(unique)


def preamble(raw, protocol, revision=398):
    label = f"plan{revision}"
    need(sha(raw[label + ".json"]) == protocol, "unapproved study")
    plan = archive.load(raw, label)
    same(plan["version"], revision)
    same(plan["cases"], CASES)
    same(plan["parts"], PARTS)
    same(plan["roles"], IDENTICAL)
    same(plan["binaries"], BINARY)
    same(plan["schedule"], list(sequence(True, revision)))
    same(plan["scope"], SCOPE)
    same(plan["rights"], WRITES)
    need(
        type(plan["texts"]) is list
        and len(plan["texts"]) == len(CASES)
        and all(type(k) is str and DIGEST.fullmatch(k) for k in plan["texts"])
        and check.number(plan["stamp"]),
        "missing commitment",
    )
    files = archive.load(raw, "staged397")
    need(
        sha(encode(files)) == plan["source"]
        and plan["worker"] == files["lab/portable_gpu/dream_offset_worker.py"],
        "different staged code",
    )
    for k, v in plan["inputs"].items():
        need(sha(raw[k]) == v, "different protocol input")
    for k, v in plan["sources"].items():
        need(
            sha((Path(__file__).parent / k).read_bytes()) == v,
            "different measurement source",
        )
    return plan


def evidence(raw, protocol, timed, revision=398):
    plan = preamble(raw, protocol, revision)
    docs = list(sequence(timed, revision))
    control = archive.unpack(raw[f"monitor{revision}.z"])
    same(sorted(control), sorted(x for _, _, x in docs))
    sessions = {k: [] for k in BINARY}
    last, utc = plan["stamp"], 0
    elapsed = peak = 0
    seen = set()
    baseline, parent = {}, {}
    criteria = None
    for stage, index, name in docs:
        record = control[name]
        start, end = record["start"], record["end"]
        doc = archive.unpack(raw[name + ".z"])
        ctrl = prior.verify_process(
            record,
            doc,
            stage=stage,
            index=index,
            name=name,
            binary=BINARY[stage],
            staged=plan["source"],
            module=WORKER,
            worker=plan["worker"],
            protocol=protocol,
        )
        need(ctrl["monitor"] not in seen, "receipt reused")
        seen.add(ctrl["monitor"])
        when = datetime.fromisoformat(start["utc"])
        need(
            when.tzinfo is not None
            and when.timestamp() > utc
            and check.number(start["start"])
            and check.number(end["end"])
            and last < start["start"] < doc["groups"][0]["preparation"][0]
            and doc["groups"][-1]["records"][-1]["run"][1] < end["end"]
            and end["end"] - start["start"] >= ctrl["elapsed_ns"],
            "run overlaps another",
        )
        if stage == "timed":
            clearance = archive.load(raw, f"qualified{revision}")
            same(clearance["criteria"], criteria)
            need(
                check.number(clearance["stamp"])
                and criteria["end_ns"] < clearance["stamp"] < start["start"]
                and start["qualified"] == sha(raw[f"qualified{revision}.json"]),
                "unqualified sham",
            )
        else:
            same(start["qualified"], None)
        sessions[stage].extend(panel(doc, stage, index, plan, baseline, parent))
        utc, last = when.timestamp(), end["end"]
        elapsed += ctrl["elapsed_ns"]
        peak = max(doc["rss_kib"], peak)
        if stage == "parent" and index == len(PARTS) - 1:
            same(sorted(parent), list(range(len(CASES))))
            criteria = {
                "protocol": protocol,
                "end_ns": last,
                "scope": SCOPE,
                "rights": WRITES,
                "release_digest": sha(encode(list(parent.values()))),
                "stock_digest": sha(encode(list(baseline.values()))),
                "unique_prompts": _inputs(baseline),
                "jobs": sum(len(c[0]) for c in CASES),
                "panels": len(CASES),
                "usd": 0,
            }
    need(criteria is not None, "missing controls")
    return (
        criteria,
        baseline,
        sessions,
        {
            "workers": len(docs),
            "process_wall_ns": elapsed,
            "rss_kib": peak,
            "end_ns": last,
        },
    )
