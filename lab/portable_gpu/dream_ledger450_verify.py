"""Replay a compressed networkless harness without importing its worker or compiler."""

import re
from collections import Counter
from datetime import datetime

from ironmule._experience_store import encode, sha

from . import dream_equal428_study as prior
from . import dream_ledger450_graph as graph
from .dream_match import need

same = prior.same
audit = prior.audit
check = audit.check
unpack = prior.unpack
load = prior.load
PIN = "733791d62153d6407164c8cf93ca8e54863bbebd985620cd5a3fdf98560153f5"
CASES = ((55, 55), (55, 26), (149, 149))
MODULE = "lab.portable_gpu.dream_ledger450_worker"
BINARY = {
    "stock": audit.BINARY["stock"],
    "baseline": audit.BINARY["exact"],
    "checked": "58e37bc49c644d39ecfa860dd13c18741b5525b53e8942486679f63b0f8ffb87",
    "observer": "a22a99724536ae52ac717ef2aaed0317f2731fec351b4bbed43b3618bd454079",
}
EXPECTED = {
    "stock": (("off", False),),
    "baseline": (("capture", False), ("both", False), ("bundle", False)),
    "checked": (("both", True), ("bundle", True), ("both", False)),
    "observer": (("bundle", False), ("both", True), ("bundle", True), ("both", False)),
}
STATUS = [0, 1, 0, -1, 1, 0, -1, -1, -1, -1, -1, 0, 0]


def process(raw, name, source, protocol, binary, stage, index, module, previous):
    start = load(raw, name + "-start")
    end = load(raw, name + "-end")
    ctrl = end["receipt"]
    same(sorted(end), ["end", "receipt", "start"])
    same(
        sorted(ctrl),
        [
            "argv",
            "children",
            "elapsed_ns",
            "monitor",
            "status",
            "stderr",
            "stdout",
            "tag",
        ],
    )
    text = raw[name + ".stderr"].decode("utf-8")
    args = ["-m", module, binary, stage, str(index)]
    prior.study.survey.processes._process(
        ctrl, name, args, raw[name + ".monitor"].decode("ascii"), text.encode()
    )
    same(
        start,
        {
            "id": index,
            "phase": stage,
            "start": start["start"],
            "binary": binary,
            "argv": ctrl["argv"],
            "protocol": protocol,
            "source": source,
            "utc": start["utc"],
        },
    )
    when = datetime.fromisoformat(start["utc"])
    need(
        when.tzinfo is not None
        and when.timestamp() > previous[1]
        and check.number(start["start"])
        and check.number(end["end"])
        and previous[0] < start["start"]
        and end["end"] - start["start"] >= ctrl["elapsed_ns"],
        "nonserial worker",
    )
    data = raw[name + ".z"]
    need(
        sha(data) == ctrl["stdout"] and end["start"] == sha(encode(start) + b"\n"),
        "unbound compressed response",
    )
    need(
        0 < len(text) <= 8 << 20
        and text.count("attach_threadpool: call")
        == text.count("detach_threadpool: call")
        == 1
        and "matches expectation" in text
        and not re.search(
            r"(?i)fatal|error:|failed|traceback|runtime error|abort|sanitizer|invalid (?:argument|value)|mismatch",
            text.replace("set_abort_callback: call\n", ""),
        ),
        "worker diagnostics",
    )
    doc = unpack(data)
    return doc, start["start"], (end["end"], when.timestamp()), ctrl


def identity(doc, tag, index, binary, instrumented):
    same(
        sorted(doc), ["diagnostics", "identity", "index", "panels", "rss_kib", "stage"]
    )
    target = check.identity("stock")
    target["native"]["libggml-cpu"] = binary
    same([doc["stage"], doc["index"], doc["identity"]], [tag, index, target])
    same(doc["diagnostics"], STATUS if instrumented else [])
    need(
        check.number(doc["rss_kib"]) and doc["rss_kib"] <= 12 * 1024 * 1024,
        "address limit",
    )


def inspect(doc, *, cases, ids, order, origins, used, start, end, instrumented):
    tag = doc["stage"]
    prior.vector(doc["panels"], len(ids))
    cursor = start
    output = []
    for panel, i in zip(doc["panels"], ids, strict=True):
        same(sorted(panel), ["case", "inputs", "records"])
        same(panel["case"], i)
        sizes = cases[i]
        if tag == "stock":
            need(i not in origins, "repeated reference")
            prior.study._check_inputs(panel["inputs"], sizes, used)
            origins[i] = {"inputs": panel["inputs"]}
        gold = origins[i]
        same(panel["inputs"], gold["inputs"])
        expected = order(i)
        prior.vector(panel["records"], len(expected))
        saved = sha(encode(gold))
        for event, (mode, enabled) in zip(panel["records"], expected, strict=True):
            same(sorted(event), ["record", "timeline"])
            record = event["record"]
            metrics, cursor = audit.validate(record, sizes, tag, mode, gold, cursor)
            need(cursor < end, "late receipt")
            timeline = event["timeline"]
            if enabled:
                need(instrumented, "observer in an unmodified library")
                ledgers = graph.account(record["trial"], timeline, metrics)
            else:
                same(timeline, [None, None] if instrumented else [])
                ledgers = []
            output.append((i, mode, record, metrics, ledgers))
        if tag != "stock":
            same(
                sorted(gold),
                sorted(
                    ("answer", "inputs", "operators", "captures", "packets", "shapes")
                ),
            )
        if tag not in ("stock", "baseline"):
            same(sha(encode(gold)), saved)
    return output


def tech(raw, used):
    need(sha(raw["probe450.json"]) == PIN, "technical study plan")
    plan = load(raw, "probe450")
    same(plan["binary"], BINARY)
    same(plan["cases"], CASES)
    same(plan["sequence"], [[tag, 0] for tag in EXPECTED])
    last = (plan["stamp"], 0)
    counters = Counter()
    monitors = set()
    origins = {}
    signatures = {}
    peak = 0
    for tag, spec in EXPECTED.items():
        name = f"proof450-{tag}-0"
        doc, start, last, ctl = process(
            raw, name, plan["staged"], PIN, BINARY[tag], tag, 0, MODULE, last
        )
        need(ctl["monitor"] not in monitors, "duplicate worker")
        monitors.add(ctl["monitor"])
        instrumented = tag in ("checked", "observer")
        identity(doc, tag, 0, BINARY[tag], instrumented)
        out = inspect(
            doc,
            cases=CASES,
            ids=tuple(range(len(CASES))),
            order=lambda _, spec=spec: spec,
            origins=origins,
            used=used,
            start=start,
            end=last[0],
            instrumented=instrumented,
        )
        peak = max(peak, doc["rss_kib"])
        counters.update(processes=1, elapsed_ns=ctl["elapsed_ns"])
        for i, mode, _, metrics, ledgers in out:
            counters.update(
                waves=1, tokens=metrics["n"] * 2, logits=metrics["n"] * 2 * 248320
            )
            if ledgers:
                counters.update(observed=1)
                for j, entry in enumerate(ledgers):
                    key = f"{i}-{mode}-{j}"
                    sig = [
                        entry[k]
                        for k in (
                            "routes",
                            "synchronization",
                            "barrier_calls",
                            "rows",
                            "slots",
                        )
                    ]
                    same(signatures.setdefault(key, sig), sig)
                    counters.update(
                        graphs=1, nodes=graph.WIDTH, barriers=entry["barrier_calls"]
                    )
    need(
        len(signatures) == 14
        and counters["observed"] == 12
        and counters["waves"] == 33
        and counters["graphs"] == 28
        and counters["tokens"] == 132,
        "missing technical wave",
    )
    return {
        "plan": PIN,
        "unseen": sorted(
            item["prompt"] for val in origins.values() for item in val["inputs"]
        ),
        "truth": sha(encode([origins[k] for k in sorted(origins)])),
        "peak_kib": peak,
        "counts": dict(counters),
        "diagnostics": len(STATUS),
        "signatures": signatures,
        "last": last[0],
        "launch": False,
        "adopt": False,
        "g2": False,
    }
