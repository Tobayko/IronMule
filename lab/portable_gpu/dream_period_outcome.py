"""Audit the archived CPU observers of the two Q4_K weight layouts.

The public summary gives occupancy and reuse counts. The optional local
records additionally cover every child process, call and output digest.
This portable check has no model weights, so it cannot redo the separate
full numerical comparison to the independently reconstructed activations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_period_payback as pay
from .dream_match import need
from .dream_pairs494_counters import digest, same, unpack

journal = pay.journal
batch = journal.baseline
ARCHIVE = Path(__file__).with_name("results") / "q4k-paired-occupancy-20261230.json"
PIN = "fa46fec0b602bd5045bb1ca4a807adb5702b224af5f833a7f2af12b61c73e2cd"
COSTS = "688bd2b5ed990645f4f95b97677d2ffb63df58c57417956f14bd63449a1c80a6"
FORECAST = "e68191160d04974ba5b57dbbb0b8e6e2d9f0601b69b947caeb374f17abeb4d38"


def _file(path, limit):
    need(
        path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= limit,
        "missing or excessive record",
    )
    with path.open("rb") as f:
        raw = f.read(limit + 1)
    need(0 < len(raw) <= limit, "unbounded record")
    return raw


def sealed():
    raw = _file(ARCHIVE, 1 << 20)
    need(sha(raw) == PIN, "different summary")
    return json.loads(raw)


def _jobs(widths):
    return sum(
        (n + 11) // 12
        for n in (widths[0] + sum(widths[5:9]), sum(widths[1:5]), sum(widths[9:]))
    )


def _pack(chain):
    for offset in range(0, 256, 6):
        ticket, _, _ = chain._take("pack")
        n = min(6, 256 - offset)
        hashes = ("before", "after", "forward", "inverse")
        need(
            set(ticket) == {"offset", "total", *hashes}
            and ticket["offset"] == offset
            and ticket["total"] == n
            and all(digest(ticket[k]) for k in hashes)
            and len({ticket[k] for k in hashes}) == 4,
            "incomplete conversion",
        )
        name = f"pack725x{chain.depth}x{offset}"
        specs = [
            ("pack", name + "f", journal.EMPTY, ticket["forward"], ticket["after"]),
            ("pack", name + "r", journal.EMPTY, ticket["inverse"], ticket["before"]),
        ]
        receipts, start, end = chain._take("packed")
        chain.costs.update(journal.pair(receipts, specs, start, end, chain.seen))
        chain.offset += n


def _frame(chain, frame, ordinal, index, n, catalog, histogram):
    widths = []
    for row in frame["samples"]:
        s = row["sample"]
        w = s["width"]
        need(
            type(w) is int
            and 0 <= w <= 16
            and digest(s["header"])
            and digest(row["reference"]),
            "corrupt sample",
        )
        same(
            s,
            {
                "graph": index // 3,
                "layer": index % 3,
                "mode": "pair" if w > 8 else "single",
                "n": n,
                "width": w,
                "header": s["header"],
            },
        )
        prior, delta = catalog[w]
        same(
            row,
            {
                "sample": s,
                "reference": row["reference"],
                "words": 1024 * w,
                "prior": prior,
                "delta": delta,
            },
        )
        widths.append(w)
        histogram[w] += 1
    need(1 <= len(widths) <= 12, "invalid frame")
    kind = batch.core.trace.BOUND.mode(widths[0], False)
    dims = batch.size(kind, widths)
    need(digest(frame["control"]) and digest(frame["reader"]), "invalid stream hash")
    same(
        frame,
        dict(
            control=frame["control"],
            reader=frame["reader"],
            samples=frame["samples"],
            performance=None,
            **journal.SHADOW,
        ),
    )
    inv, _, _ = chain._take("invocation")
    planned = inv["proposal"]
    order = ["control", "reader"] if ordinal % 2 == 0 else ["reader", "control"]
    same(inv, {"index": index, "ordinal": ordinal, "proposal": planned, "order": order})
    need(
        digest(planned["parent"])
        and digest(planned["vectors"])
        and type(planned["bytes"]) is int
        and 0 < planned["bytes"] < 8 << 20,
        "bad forecast",
    )
    same(
        planned,
        dict(
            scope=journal.pred.STUDY,
            stdout=frame["reader"],
            bytes=planned["bytes"],
            parent=planned["parent"],
            vectors=planned["vectors"],
            **journal.SHADOW,
        ),
    )
    value, before, after = chain._take("measured")
    receipts = value["receipts"]
    same(
        value, {"ordinal": ordinal, "receipts": receipts, "metrics": sha(encode(frame))}
    )
    images = {
        "control": batch.IMAGES[kind],
        "reader": journal.pred.audit.host.PAGES[kind],
    }
    need(len(receipts) == 2, "incomplete pair")
    specs = []
    for label, record in zip(order, receipts, strict=True):
        inputs = planned["vectors"] if label == "reader" else record["payload"]
        specs.append(
            (label, f"qwen725x{ordinal}{label}", images[label], inputs, frame[label])
        )
    chain.costs.update(journal.pair(receipts, specs, before, after, chain.seen))
    chain.jobs += 1
    chain.control_first += int(order[0] == "control")
    chain.words += dims["words"]


def _records(root, layer, draws, catalog, seen):
    depth = layer["depth"]
    lines = _file(root / f"depth{depth}.jsonl", 16 << 20)
    chain = journal.Journal(lines, depth, layer["seal"], seen)
    _pack(chain)
    for index, start, n, widths, cost in draws:
        signature, _, _ = chain._take("graph")
        proof = signature["signature"]
        need(
            proof["index"] == index
            and proof["words"] == 8192 * n
            and all(
                digest(proof[k]) for k in ("before", "expected", "order", "q", "source")
            ),
            "changed graph",
        )
        same(signature, {"index": index, "signature": proof})
        raw = _file(root / f"graph724x{index}.z", 2 << 20)
        payload = unpack(raw)
        output = json.loads(payload)
        frames = output["frames"]
        need(len(frames) == _jobs(widths), "missing calls")
        histogram = [0] * 17
        for ordinal, frame in enumerate(frames, start):
            _frame(chain, frame, ordinal, index, n, catalog, histogram)
        same(histogram, widths)
        expected = dict(index=index, **cost, frames=frames, **journal.SHADOW)
        need(payload == encode(expected), "changed counters")
        chain._expect(
            "complete",
            {
                "index": index,
                "jobs": chain.jobs,
                "words": chain.words,
                "output": sha(raw),
            },
        )
        chain.index += 3
    same(chain.finish(), layer)


def verify(summary, records=None):
    need(
        summary["schema"] == "ironmule.paired-host-audit/1"
        and summary["contract"] == journal.CONTRACT
        and summary["baseline"] == journal.INVENTORY
        and summary["counter_source"] == pay.panel.DIGEST
        and summary["performance"] is None
        and summary["evidence"] == "cpu_shadow"
        and summary["g2"] is False
        and all(summary[k] is False for k in journal.SHADOW),
        "changed inputs or promotion",
    )
    need(sha(encode(summary) + b"\n") == PIN, "mutated audit")
    if records is not None:
        names = {f"depth{i}.jsonl" for i in range(3)} | {
            f"graph724x{i}.z" for i in range(111)
        }
        need(
            records.is_dir()
            and not records.is_symlink()
            and {p.name for p in records.iterdir()} == names,
            "missing or unexpected journal files",
        )
    catalog = pay.prices(pay.panel.DATA.read_bytes())
    geo = summary["geometry"]
    costs, totals = pay.project(geo, catalog, pay.aligned_pairs())
    need(
        sha(encode(costs)) == COSTS == summary["counts"]
        and sha(encode(totals)) == FORECAST,
        "unexpected forecast",
    )
    same(totals, summary["summary"])
    per_depth = [[], [], []]
    offset = 0
    for i, ((_, _, n, _, h), cost) in enumerate(zip(geo["layers"], costs, strict=True)):
        per_depth[i % 3].append((i, offset, n, h, cost))
        offset += _jobs(h)
    seen = set()
    layers = summary["layers"]
    need(
        len(layers) == 3
        and len({r["seal"] for r in layers}) == 3
        and offset == batch.TRIALS,
        "missing layer",
    )
    for j, (layer, draws) in enumerate(zip(layers, per_depth, strict=True)):
        jobs = sum(_jobs(h) for _, _, _, h, _ in draws)
        first = sum(
            1
            for _, start, _, h, _ in draws
            for k in range(start, start + _jobs(h))
            if k % 2 == 0
        )
        times = layer["workers_ns"]
        need(
            layer["depth"] == j
            and digest(layer["seal"])
            and layer["jobs"] == jobs
            and layer["control_first"] == first
            and layer["children"] == 2 * jobs + 86
            and layer["words"] == sum(n * 8192 for _, _, n, _, _ in draws)
            and times.keys() == {"pack", "control", "reader"}
            and all(type(v) is int and v > 0 for v in times.values())
            and sum(times.values()) < layer["interval_ns"]
            and 0 < layer["cpu_ns"] <= layer["interval_ns"]
            and 0 < layer["peak_kib"] <= 6 << 20,
            "incomplete or overlapping work",
        )
        if records is not None:
            _records(records, layer, draws, catalog, seen)
    if records is not None:
        need(len(seen) == 6276, "missing processes")
    return dict(
        evidence="cpu_shadow",
        receipt_replay=records is not None,
        summary=totals,
        performance=None,
        g2=False,
        **journal.SHADOW,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--records",
        type=Path,
        help="Also cross-check the optional local journals and all 111 records",
    )
    print(
        json.dumps(
            verify(sealed(), cli.parse_args().records), sort_keys=True, allow_nan=False
        )
    )
