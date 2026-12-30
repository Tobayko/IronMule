"""Forecast every observer byte before replaying a Q4_K graph.

Use synthetic shape trials exclusively for address-independent site counts.
Rebuild all five carry fields from the actual descriptor. A trusted caller
must provide independent oracle bytes and separately verify each binary,
weight plane, invocation and process. No timings are inferred from counts.
"""

from __future__ import annotations

import hashlib
import json

from ironmule._experience_store import encode, sha

from . import dream_holdout677_batch as baseline
from . import dream_period_replay as panel
from .dream_match import need

audit = panel.review
codes = audit.parent.codes
STUDY = "ironmule.paired-operand-holdout/1"


def catalogue(raw):
    """Retain a template only if every synthetic position and expert agrees."""
    panel.replay(raw)
    doc = json.loads(raw)
    tables = {"control": {}, "reader": {}}
    for (name, cases), entry in zip(panel.fixtures(), doc["batches"], strict=True):
        for label, table in tables.items():
            view = panel._trace(doc["threads"][label][name], label, name)
            rows = 16 if name == "pair" else 8
            stride = audit.HEADER.size + len(view.physical) * audit.SITE.size
            data = panel._counters(entry[label]["counters"], len(cases) * stride * rows)
            for i, c in enumerate(cases):
                for block in range(rows):
                    pos = (i * rows + block) * stride
                    record = data[pos : pos + stride]
                    route = (c.label(), c.width, block // 8)
                    carry = audit.carries if label == "reader" else audit.parent.carries
                    expected = codes.CARRIES.pack(*carry(c, block))
                    key = (record[: codes.START], record[codes.STOP :])
                    need(
                        expected == record[codes.START : codes.STOP]
                        and table.setdefault(route, key) == key,
                        "shape alone cannot predict this reader",
                    )
    need(
        tables["control"].keys() == tables["reader"].keys()
        and len(tables["reader"]) == 34,
        "incomplete path coverage",
    )
    return tables


def commitment(table):
    return sha(
        encode([[list(k), sha(a), sha(b)] for k, (a, b) in sorted(table.items())])
    )


def expected(table, case, block):
    need(
        type(case) is audit.group.Case
        and not case.legacy
        and type(block) is int
        and 0 <= block < (16 if case.width > 8 else 8),
        "different replay scope",
    )
    kind = audit.parent.path(case)
    head, tail = table[case.label(), case.width, block // 8]
    record = head + codes.CARRIES.pack(*audit.carries(case, block)) + tail
    need(
        len(record)
        == audit.HEADER.size + audit.host.reader.VIEW[kind] * audit.SITE.size,
        "wrong extent",
    )
    return record


def _parts(cases, packet, magic):
    need(
        type(cases) is tuple
        and 0 < len(cases) <= 12
        and type(packet) is bytes
        and packet[:8] == magic + len(cases).to_bytes(4, "little"),
        "wrong packet or group count",
    )
    at = 8
    for c in cases:
        need(type(c) is audit.group.Case, "invalid routing case")
        n = len(c.header())
        need(packet[at : at + n] == c.header(), "changed descriptor")
        at += n
        stop = at + (audit.host.PAIR if c.width else 0)
        end = stop + c.width * audit.group.QUANTIZED
        need(end <= len(packet), "missing operands")
        yield packet[at:stop], packet[stop:end]
        at = end
    need(at == len(packet), "trailing operands")


def bind_inputs(cases, inherited, canonical, packed):
    """Prove that only the designated permutation of each weight pair changed."""
    baseline.validate(inherited)
    need(
        type(canonical) is bytes
        and sha(canonical) == inherited["vectors"]
        and len(canonical) == inherited["size"],
        "different control operands",
    )
    left = _parts(cases, canonical, b"PG93")
    right = _parts(cases, packed, audit.host.MAGIC)
    for (old, x), (new, y) in zip(left, right, strict=True):
        need(x == y, "changed activation")
        if old:
            need(
                audit.host.packing.independent(audit.host.FORM, old) == new,
                "wrong weight permutation",
            )
    return sha(packed)


def forecast(table, cases, truths, inherited, packed):
    """Tie predictions to one control invocation without seeing either response."""
    baseline.validate(inherited)
    need(
        type(cases) is tuple
        and 0 < len(cases) <= 12
        and type(truths) is tuple
        and len(truths) == len(cases)
        and type(packed) is bytes
        and len(packed) == inherited["size"],
        "malformed operands",
    )
    for _ in _parts(cases, packed, audit.host.MAGIC):
        pass
    identity = baseline.core.identity(
        baseline.STUDY,
        inherited["index"],
        inherited["ordinal"],
        inherited["kind"],
        cases,
    )
    need(
        all(identity[k] == inherited[k] for k in identity)
        and sha(b"".join(truths)) == inherited["answers"],
        "incorrect reference or order",
    )
    extent = 0
    predicted = hashlib.sha256()
    for c, truth in zip(cases, truths, strict=True):
        need(type(truth) is bytes and len(truth) == 4096 * c.width, "incomplete answer")
        for j in range(16 if c.width > 8 else 8):
            body = expected(table, c, j)
            predicted.update(body)
            extent += len(body)
        predicted.update(truth)
        extent += len(truth)
    need(0 < extent < 8 << 20, "unbounded prediction")
    return {
        "scope": STUDY,
        "parent": sha(encode(inherited)),
        "vectors": sha(packed),
        "stdout": predicted.hexdigest(),
        "bytes": extent,
        **audit.host.reader.full.builder.DENY,
    }


def verify(table, cases, truths, inherited, packed, plan, observed):
    need(
        encode(plan) == encode(forecast(table, cases, truths, inherited, packed)),
        "prediction changed",
    )
    need(
        type(observed) is bytes
        and len(observed) == plan["bytes"]
        and sha(observed) == plan["stdout"],
        "different counters or model output",
    )
    pos = 0
    for case, truth in zip(cases, truths, strict=True):
        for j in range(16 if case.width > 8 else 8):
            record = expected(table, case, j)
            need(observed[pos : pos + len(record)] == record, "changed issue or carry")
            pos += len(record)
        need(observed[pos : pos + len(truth)] == truth, "wrong numerical answer")
        pos += len(truth)
    need(pos == len(observed), "trailing output")
    return sha(observed)
