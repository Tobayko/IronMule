"""Preserve launch API identity by kernel position before the V131 projection.

Only a consistency check. A missing edge common to every pass can still
escape. Never consume a CUPTI loss counter alongside the profiler.
"""

import json
import re
from collections import Counter
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_capture143 as host
from .dream_match import need

cov = host.check.cov
bias = host.bias
trace = cov.trace
LOSS = re.compile(
    r"drop(?:ped|count)|lost(?:activity|records?|events?|count)|(?:record|event)loss|overflow"
)


def fields(pairs):
    data = cov._pairs(pairs)
    for k, v in data.items():
        key = re.sub("[^a-z0-9]", "", k.lower())
        if LOSS.search(key):
            need(type(v) is int and v == 0, "explicit activity loss")
    return data


def _edges(events):
    hosts = cov.launches(events)
    details = {}
    for e in events:
        api = e.get("cat")
        if api not in cov.HOST or not cov.HOST[api].fullmatch(e["name"]):
            continue
        c = e["args"]["correlation"]
        pid = trace.natural(e["pid"]) if "pid" in e else None
        details.setdefault(c, {})[api] = [e["name"], pid, e["tid"]]
    return hosts, details


def marker(rows, left, right, hosts, details, signatures):
    base = []
    snapshots = []
    counts = Counter()
    for row in rows:
        t, _, c, context, stream = row[:5]
        kind = cov.pair(hosts, c, left, right, t)
        layers = details.pop(c)
        need(len({v[1] for v in layers.values()}) == 1, "different host process")
        signature = [len(base), signatures[c], context, stream, layers]
        if len(row) == 8 and trace.PROBE.match(row[5]):
            snapshots.append(signature)
        else:
            base.append(signature)
        counts[kind] += 1
    need(base, "no underlying launches")
    return cov.stamp(base), cov.stamp(snapshots), counts


def describe(scope, label, ref, step, raw, record):
    """Derive two ordered fingerprints from the supervisor's original bytes."""
    need(type(raw) is bytes and 0 < len(raw) <= 512 << 20, "raw extent")
    events = json.loads(raw, object_pairs_hook=fields)["traceEvents"]
    need(type(events) is list and 0 < len(events) <= 2_000_000, "trace extent")
    hosts, details = _edges(events)
    data, seq = bias.project(events)
    saved = host.parse(record)
    need(
        encode([data, seq]) == encode([saved["trace"], saved["sequence"]]),
        "raw projection mismatch",
    )
    bound = bias.ticket(scope, label, ref, saved["inputs"], step)
    signatures = {r[2]: h for r, h in zip(data["kernels"], seq, strict=True)}
    totals = Counter()
    bodies = []
    probes = []
    for left, right, rows in trace._windows(data, ref, bound, label):
        body, probe, count = marker(rows, left, right, hosts, details, signatures)
        bodies.append(body)
        probes.append(probe)
        totals.update(count)
    need(
        not hosts and not details and totals.total() == len(data["kernels"]),
        "unpaired launch",
    )
    return {"body": bodies, "probe": probes, "counts": dict(totals)}


class Series:
    """Compare positions across the whole run and separately across both B passes."""

    def __init__(self):
        self.body = self.probe = None
        self.step = 0
        self.failed = False

    def add(self, i, role, proof):
        need(not self.failed, "closed API series")
        self.failed = True
        need(
            type(i) is int
            and i == self.step < len(bias.SCHEDULE)
            and role == bias.SCHEDULE[i],
            "API order",
        )
        n = sum(s["count"] for s in proof["probe"])
        need(
            (n > 0 if role == "B" else n == 0)
            and len(proof["probe"]) == len(proof["body"]) > 0
            and all(s["count"] > 0 for s in proof["body"])
            and n + sum(s["count"] for s in proof["body"])
            == sum(proof["counts"].values()),
            "missing launch class",
        )
        body = sha(encode(proof["body"]))
        need(self.body in (None, body), "underlying launch API drift")
        self.body = body
        if role == "B":
            probe = sha(encode(proof["probe"]))
            need(self.probe in (None, probe), "probe launch API drift")
            self.probe = probe
        self.step += 1
        self.failed = False

    def finish(self):
        need(
            not self.failed
            and self.step == len(bias.SCHEDULE)
            and self.body
            and self.probe,
            "incomplete API series",
        )
        self.failed = True
        return {"body": self.body, "probe": self.probe, "event_loss_excluded": False}


def receipt(scope, label, i, raw, record, packets, attachment, proof):
    parent = host.receipt(scope, label, i, raw, record, packets, attachment)
    need(type(proof) is bytes and 0 < len(proof) < 1 << 20, "bad launch proof")
    return sha(
        encode(["edges155", sha(Path(__file__).read_bytes()), parent, sha(proof)])
    )


class Capture(host.Capture):
    """Run the full V143 chain. The independent supervisor must retain and seal
    each raw pass with the new proof. A rejected pass poisons the series.
    """

    def __init__(self, scope, label, reference, catalog, report, retain):
        need(callable(retain), "missing launch supervisor")
        self.series = Series()
        self.api_pins = []

        def seal(i, role, raw, record, packets, attachment):
            args = (scope, label, i, raw, record, packets, attachment)
            proof = describe(scope, label, self.ref, i, raw, record)
            data = encode(proof)
            pin = receipt(*args, data)
            need(
                retain(i, role, raw, record, packets, attachment, data) == pin,
                "unsealed launch API",
            )
            self.series.add(i, role, proof)
            self.api_pins.append(pin)
            return host.receipt(*args)

        super().__init__(scope, label, reference, catalog, report, seal)

    def _once(self, engine, runner, ref, clock):
        result, prior = super()._once(engine, runner, ref, clock)
        need(
            len(set(self.api_pins)) == len(self.api_pins) == len(bias.SCHEDULE),
            "missing launch receipts",
        )
        return result, {
            **prior,
            "api": self.series.finish(),
            "api_pins": self.api_pins.copy(),
        }
