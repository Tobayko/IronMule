"""Recheck CPU capture, unseen ranking and producer attestation without tensors.

The reference activation bytes stay at the measurement site. Only the producer
was exercised at this point. Reader totals here remain shape projections even
if a subsequent numerical study exercised the reader.
"""

import json

from ironmule._experience_store import encode, sha

from . import dream_holdout662_evidence as evidence
from . import dream_holdout663_cost as pricing
from . import dream_holdout663_groups as panel
from . import dream_holdout664_proof as steps
from . import dream_transcript671_benchmark as benchmark
from .dream_match import need
from .dream_pairs494_counters import get, same, unpack


def _fingerprint(value):
    return sha(encode(value))


def _unpack(raw, name):
    original = unpack(raw[name + ".z"])
    value = json.loads(original)
    need(encode(value) == original, "noncanonical transcript")
    return value


def training(raw):
    anchor = get(raw, "anchor662")
    intent = get(raw, "intent662")
    record = get(raw, "reviewed662")
    faults = get(raw, "faults662")
    for item in (anchor, intent):
        benchmark.pins(raw, item["pins"])
    benchmark.no_rights(intent, record, faults)
    benchmark.pins(raw, record["documents"])
    blobs = {k: raw[k + ".json"] for k in evidence.BLOBS}
    same(anchor["witness"], evidence.witness(blobs))
    need(
        intent["seen"] == sha(blobs["seen662"])
        and intent["prior"] == sha(blobs["policy661"])
        and anchor["prior"] == _fingerprint(intent)
        and anchor["digest"] == record["input"] == faults["prior"]
        and faults["reviewed"] == sha(raw["reviewed662.json"]),
        "changed capture links",
    )
    inputs, _, samples, results, methods, clocks = evidence.replay(
        blobs, anchor["digest"]
    )
    same(results, get(raw, "curve662"))
    source = inputs["source661"]
    benchmark.pins(raw, source["controller_files"])
    benchmark.pins(raw, source["review"])
    need(
        source["controller"] == sha(raw["frames661.py"])
        and source["sandbox"] == sha(raw["record661.py"])
        and source["files"] == _fingerprint(get(raw, "manifest661")),
        "wrong worker scope",
    )
    for pos, group in enumerate(inputs["groups661"]):
        name = f"capture661-{pos}"
        for tag, field in (("", "doc"), ("-begin", "begin"), ("-end", "end")):
            same(group[field], get(raw, name + tag))
        need(
            group["monitor"].encode("ascii") == raw[name + ".monitor"],
            "lost CPU receipt",
        )
    same(clocks, get(raw, "host662"))
    same(
        _unpack(raw, "clocks661"),
        [evidence.scope.clock(t) for t in inputs["groups661"]],
    )
    learn = evidence.learning
    for (data, identity, commit), name in zip(samples, learn.ORDER, strict=True):
        need(
            data == raw["panel662-" + name + ".json"]
            and sha(data) == identity
            and methods[name]["plan_sha256"] == commit,
            "changed learning input",
        )
        same(methods[name], get(raw, "ranking662-" + name))
    need(
        inputs["policy661"]["t"] < intent["t"] < inputs["prepare661"]["t"]
        and inputs["accepted661"]["end"]
        < record["start"]
        < record["end"]
        < faults["start"]
        < faults["end"]
        and record["next"] == results["curve"]["next"]
        and sum(faults["counts"].values()) == faults["total"] == 8374,
        "incomplete learning trial",
    )
    same(
        faults["counts"],
        {
            "capacity": 7,
            "displaced": 111,
            "displaced_call": 120,
            "doubled": 480,
            "exposure": 7,
            "graph": 74,
            "identity": 111,
            "logits": 1062,
            "missing": 9,
            "missing_worker": 6,
            "monitor": 36,
            "omitted": 480,
            "policy": 6,
            "rekeyed": 120,
            "selection": 1062,
            "timestamp_digest": 4260,
            "unlinked": 396,
            "witness": 27,
        },
    )
    return inputs, results["curve"], clocks, faults


def _group(tables, source, row):
    rec = row["identity"]
    h = source[rec["call"]]["blocks"][rec["segment"]][rec["layer"]]
    need(sha(encode(h)) == rec["map"] and sum(h) == 8 * rec["n"], "replaced histogram")
    writer = row["writer"]
    old, new = (writer[k] for k in ("plain", "tagged"))
    for name in ("map", "ids", "n"):
        same(rec[name], old[name])
        same(rec[name], new[name])
    for name in ("permutation", "empty", "before_leader"):
        same(old[name], new[name])
    same(old["grouped"], 0)
    need(old["table"] != new["table"], "no tag")
    layout = pricing.charge.Layout.count(tuple(h))
    producer = new["metrics"]
    need(
        producer["issued"] - old["metrics"]["issued"] == layout.writer
        and layout.columns == rec["n"],
        "wrong producer cost",
    )
    for key in pricing.charge.BASE[3:]:
        same(producer[key], old["metrics"][key])
    costs = pricing.profile(tables, tuple(h), producer)
    same(row["counts"], _fingerprint(costs))
    same(row["layer"]["widths"], list(layout.widths))
    same(row["reader"], {k: t["reader"] for k, t in costs.items()})
    same(row["totals"], {k: t["combined"] for k, t in costs.items()})
    same(row["bands"], costs["v646"]["bands"])
    same(row["expected"]["submitted_words"], rec["n"] * 8192)
    same(row["expected"]["submitted_ctas"], row["layer"]["ctas"])
    same(row["expected"]["changed"], row["bands"]["3-4"]["groups"])
    same(row["expected"]["changed_words"], row["bands"]["3-4"]["assignments"] * 1024)


def producer(raw, inputs, faults):
    calibration = get(raw, "calibrated663")
    book = get(raw, "book663")
    start = get(raw, "start664")
    rows = _unpack(raw, "history664")
    close = get(raw, "end664")
    response = get(raw, "response664")
    answer = response["proof"]
    benchmark.no_rights(calibration, book, start, close, answer)
    for record in (calibration, book):
        benchmark.pins(raw, record["pins"])
    tables = pricing.inventory(raw)
    same(book["tables"], {k: t[0] for k, t in tables.items()})
    same(book["tables"], calibration["tables"])
    old_histograms = {
        role: [
            layer
            for rec in get(raw, name)
            for block in rec["blocks"]
            for layer in block
        ]
        for role, name in (("original", "maps481"), ("expanded", "maps571"))
    }
    measured = pricing.same_archive(
        tables, get(raw, "census637"), _unpack(raw, "costs652"), old_histograms
    )
    same(calibration["archived"], _fingerprint(measured))
    same(calibration["ir"], steps.PROGRAMS)
    same(book["worker_order"], list(steps.ORDERS))
    same(book["programs"], steps.PROGRAMS)
    need(
        _fingerprint(calibration) == book["prior"]
        and calibration["cpu"] == book["cpu"]
        and calibration["layers"] == 246
        and calibration["producers"] == 159
        and book["study"] == pricing.STUDY == sha(raw["plan663.md"])
        and book["observations"] == _fingerprint(inputs["outcome661"])
        and faults["end"] < book["t"] < start["start"]
        and close["end"] < response["start"] < response["end"],
        "changed producer order",
    )
    work = steps.verify(book, start, rows, close)
    projections = _unpack(raw, "expected663")
    summary = panel.combine(projections, inputs["outcome661"])
    for row in projections:
        _group(tables, inputs["maps661"], row)
    same(summary, get(raw, "decision663"))
    need(
        book["projection"] == _fingerprint(projections)
        and book["decision"] == _fingerprint(summary),
        "changed projection",
    )
    counts = {
        "words": sum(item["expected"]["submitted_words"] for item in projections),
        "updated": sum(item["expected"]["changed_words"] for item in projections),
        "input_bytes": 0,
        "returned_bytes": 0,
    }
    for i, entry in enumerate(rows):
        offset, number, key = steps.layout(i)
        subset = projections[offset : offset + number]
        sizes = [v["identity"]["n"] for v in subset]
        counts["input_bytes"] += 8 + 4 * number + 8 * sum(sizes)
        counts["returned_bytes"] += sum(pricing.MACHINE.size(key, n) for n in sizes)
        name = steps.tag(i)
        same(entry["claim"], get(raw, "spent-" + name))
        same(
            {k: entry[k] for k in ("finished", "step", "monitor")},
            get(raw, "result-" + name),
        )
        need(
            entry["monitor"].encode("ascii") == raw[name + ".monitor"],
            "worker receipt mismatch",
        )
    same(
        answer,
        dict(
            summary=book["decision"],
            observed=book["projection"],
            reader="projection_only",
            producer="isolated_cpu_instruction_replay",
            baseline=_fingerprint(book),
            steps=_fingerprint(rows),
            seal=work,
            counts=counts,
            receipts=[_fingerprint(rows[i : i + 6]) for i in range(0, len(rows), 6)],
            **benchmark.RIGHTS,
        ),
    )
    need(
        sum(response["rejected"].values()) == 3495
        and raw["review664.log"].endswith(
            f"verified 111 3495 {summary['next']} {_fingerprint(answer)}\n".encode()
        ),
        "incomplete verification",
    )
    return summary, work, counts


def replay(raw):
    inputs, curve, clocks, faults = training(raw)
    summary, work, counts = producer(raw, inputs, faults)
    return dict(
        observed=inputs["accepted661"],
        curve=curve,
        host=clocks,
        writer=work,
        changes=summary,
        bytes_and_words=counts,
        faults={
            "capture": faults["counts"],
            "writer": get(raw, "response664")["rejected"],
        },
        g2=False,
        **benchmark.RIGHTS,
    )
