"""Verify workload, independent reference, worker ledgers and output identities."""

import json
import zlib

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_census337 as nodes
from .dream_match import need

check = nodes.check
same = check.same
BINARY = {
    "stock": check.STOCK,
    "parent": check.RELEASE,
    "checked": "58c3b3421dd64006cbc0bce0e96aa032f3325b0a7824ea260acf00aad9b66c89",
    "timed": "75e1d71975672c07623501120ab8a3f44f0612dd14d49fe32642e2bb9e8b15c5",
}
CASES = (
    (55, 55),
    (26, 26),
    (55, 26),
    (149, 149),
    (55, 55),
    (61, 61),
    (26, 55),
    (24, 73),
    (55, 55, 26, 26),
    (55, 55, 26, 26, 31, 31, 35, 55),
    (55, 55),
    (149, 149),
    (39, 39),
    (26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55),
)
SPLIT = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9), (10, 11, 12), (13,))
SCHEDULE = {"stock": (0,), "parent": (0,), "checked": (1,), "timed": (0, 1, 0, 1, 0, 0)}


def unpack(data):
    need(type(data) is bytes and 0 < len(data) <= 8 << 20, "oversize record")
    stream = zlib.decompressobj()
    try:
        raw = stream.decompress(data, 32 << 20)
        need(
            stream.eof and not stream.unused_data and not stream.unconsumed_tail,
            "framing",
        )
        doc = json.loads(raw)
    except (zlib.error, UnicodeError, RecursionError) as exc:
        raise ValueError("invalid wave") from exc
    need(raw == encode(doc) + b"\n", "noncanonical wave")
    return doc


def measure(row, sizes, grouped, mode):
    """Reuse the original delivery contract. Verify each eligible M call separately."""
    same(row["mode"], mode)
    ledger = dict(row)
    workers = ledger.pop("workers")
    calls = ledger["calls"]
    ledger["mode"] = 0
    ledger["calls"] = [
        {k: v for k, v in c.items() if k not in ("fence", "window")} | {"ops": []}
        for c in calls
    ]
    baseline = check.measure(ledger, sizes, 0)
    need(
        type(workers) is list and len(workers) == 2 * mode,
        "missing or unexpected observer",
    )
    for w in workers:
        need(
            set(w) == {"graph", "pieces"}
            and type(w["graph"]) is list
            and type(w["pieces"]) is list
            and len(w["graph"]) == nodes.COUNT * len(calls) <= 8192
            and 0 < len(w["pieces"]) <= 32768,
            "unbounded worker data",
        )
    state = {"cpu": [0, 0], "cursor": [0, 0]}
    packets, records = [], []
    raw_cpu = 0
    previous_thread = 0
    for i, c in enumerate(calls):
        need(
            set(c) == {"prefill", "rows", "slots", "marks", "ops", "window", "fence"},
            "call fields",
        )
        _, start, stop, _, _ = c["marks"]
        check.vector(c["window"], 4)
        a, b, u, v = c["window"]
        need(start <= a < b <= stop and previous_thread <= u < v, "native boundary")
        previous_thread = v
        allowed = grouped and c["prefill"] and c["rows"] <= 128
        if allowed:
            part, signature = check.operations(c["ops"], c["rows"], 2, a, b)
            raw_cpu += part["worker_ns"]
            packets.append(signature)
        else:
            same(c["ops"], [])
        if mode:
            result = nodes.graph(workers, c, i, state)
            result["elapsed"]["wrapper"] = (stop - start) - (b - a)
            result["caller_cpu"] = v - u
            result["rows"] = c["rows"]
            result["slots"] = c["slots"]
            need(
                sum(result["elapsed"].values()) == stop - start,
                "call duration mismatch",
            )
            records.append(result)
        else:
            same(c["fence"], [])
    same(state["cursor"], [len(w["pieces"]) for w in workers] if mode else [0, 0])
    need(raw_cpu <= baseline["cpu"], "M CPU time double-counted")
    if mode:
        expenses = baseline["phases"]["outer"] + baseline["phases"]["probes"]
        need(
            expenses + sum(sum(x["elapsed"].values()) for x in records)
            == baseline["ns"]["wall"]
            and sum(sum(x["cpu"].values()) for x in records) <= baseline["cpu"],
            "incomplete wall or CPU ledger",
        )
    return {
        "ns": baseline["ns"],
        "outer": baseline["phases"]["outer"],
        "checks": baseline["phases"]["probes"],
        "cpu": baseline["cpu"],
        "packets": sha(encode(packets)),
        "trace": records,
    }


def panel(doc, stage, index, stock=None, exposure=None):
    need(type(index) is int and 0 <= index < len(SPLIT) and stage in BINARY, "panel")
    identity = check.identity("stock")
    identity["native"]["libggml-cpu"] = BINARY[stage]
    same([doc["stage"], doc["index"], doc["identity"]], [stage, index, identity])
    need(
        set(doc) == {"groups", "identity", "stage", "index", "rss_kib"}
        and check.number(doc["rss_kib"])
        and doc["rss_kib"] <= 12 * 1024 * 1024,
        "footprint",
    )
    last = cpu = 0
    panels = {}
    for offset, (idx, group) in enumerate(
        zip(SPLIT[index], doc["groups"], strict=True)
    ):
        sizes = CASES[idx]
        need(
            set(group) == {"seed", "sizes", "inputs", "records", "preparation"},
            "group fields",
        )
        same([group["seed"], group["sizes"]], [33601 + 2 * idx, list(sizes)])
        check.vector(group["preparation"], 2)
        start, end = group["preparation"]
        need(last < start < end, "preparation")
        last = end
        reference = stock["groups"][offset] if stage != "stock" else None
        for n, token in zip(sizes, group["inputs"], strict=True):
            need(
                set(token) == {"length", "prompt"}
                and DIGEST.fullmatch(token["prompt"]),
                "prompt",
            )
            same(token["length"], n)
        if reference:
            same(group["inputs"], reference["inputs"])
        results = []
        for mode, record in zip(SCHEDULE[stage], group["records"], strict=True):
            item = measure(record, sizes, stage != "stock", mode)
            need(last < record["run"][0] and cpu < record["process"][0], "mixed clocks")
            last = record["run"][1]
            cpu = record["process"][1]
            if reference:
                for key in check.KEYS:
                    same(record[key], reference["records"][0][key])
            if stage in ("parent", "timed"):
                same(item["packets"], exposure[idx][0]["packets"])
                if mode:
                    same(
                        [t["pattern"] for t in item["trace"]],
                        [t["pattern"] for t in exposure[idx][0]["trace"]],
                    )
            results.append(item)
        panels[idx] = results
    return panels


def qualify(data):
    seen = set()
    exposures, base = {}, {}
    for part in range(len(SPLIT)):
        ref = data["stock", part]
        panel(ref, "stock", part)
        clean = panel(data["checked", part], "checked", part, ref)
        incumbent = panel(data["parent", part], "parent", part, ref, clean)
        exposures.update(clean)
        base.update(incumbent)
        for group in ref["groups"]:
            for token in group["inputs"]:
                need(token["prompt"] not in seen, "cross-panel prompt reuse")
                seen.add(token["prompt"])
    return (
        {
            "observed": len(exposures),
            "requests": len(seen),
            "logits_per_arm": len(seen) * 2 * 248320,
            "prompts": sha(encode(sorted(seen))),
            "cold": True,
            "sanitizer": "undefined,bounds in observer unit",
            "adopt": False,
            "training_labels": 0,
        },
        exposures,
        base,
    )
