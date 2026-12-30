"""Bind original and broadened layer orders to the measured producer responses."""

from collections import Counter
from itertools import groupby

from ironmule import expert_dispatch_delta as delta
from ironmule._experience_store import encode, sha

from . import dream_coverage591_routes as assignment
from . import dream_lanes511_activity as active
from . import dream_occupancy649_trace as stats
from .dream_match import need
from .dream_pairs494_counters import same

reader = assignment.reader
HISTORICAL = delta.Replay(delta.Bound(4, 2), stats.BOUND, True)
ADDITIONAL = delta.Replay(delta.Bound(4, 2), stats.BOUND, False)
PRIMARY = "original"
TRANSFER = "expanded"
SCOPES = {PRIMARY: HISTORICAL, TRANSFER: ADDITIONAL}
LIMITS = {
    PRIMARY: (87, 2374, 48144384, 26977, 2957, 10257408),
    TRANSFER: (159, 304, 10113024, 2844, 2844, 10113024),
}


def bind(graph, program, ref, block, outputs, writers, old):
    """Match captured ranks, verified producer and independent pair reconstruction."""
    need(
        type(graph) is int
        and graph in range(len(reader.direct.SIZES))
        and type(program) is bytes
        and ref["index"] == graph
        and ref["n"] == reader.direct.SIZES[graph]
        and ref["program"] == sha(program)
        and len(old) == len(outputs) == len(writers) == len(block) == 3,
        "changed graph or producer",
    )
    by_layer = [
        tuple(g)
        for _, g in groupby(reader.cases(graph, program), lambda case: case.layer)
    ]
    layers = []
    for j, (cases, raw, response, counts, census) in enumerate(
        zip(by_layer, outputs, writers, block, old, strict=True)
    ):
        n = ref["n"]
        i = graph * 3 + j
        begin = 8 + j * n * (8 + reader.QUANTIZED)
        ids = program[begin : begin + 8 * n]
        need(
            len(counts) == 256
            and tuple(counts) == assignment.producer.permutation(ids)[1]
            and sha(ids) == ref["source"][j]["ids"]
            and response["hardware"] is False,
            "wrong ranks",
        )
        same(active.audit("tagged", ids, raw), response)
        hist = census["widths"]
        same(
            census["identity"],
            {"index": i, "map": sha(encode(list(counts))), "ids": sha(ids), "n": n},
        )
        same(census["writer"], response["metrics"])
        doc = {
            "identity": census["identity"] | {"layer": j},
            "groups": sum(hist[9:]),
            "singles": sum(hist[1:9]),
        }
        layer = assignment.join(i, ids, raw, response, doc)
        record = layer.record()
        need(
            layer.cases == cases
            and record["widths"] == hist
            and record["ctas"] == 8 * (n + 256),
            "descriptor inversion disagrees with writer",
        )
        layers.append(layer)
    return tuple(layers)


def groups(layer, scope):
    need(
        type(layer) is assignment.Layer and type(scope) is str and scope in SCOPES,
        "unknown replay scope",
    )
    job = SCOPES[scope]
    widths = tuple(c.width for c in layer.cases)
    cuts = job.partition(widths)
    report = job.verify(widths, cuts)
    rec = layer.record()
    selected = []
    need(
        rec["assigned"] * 1024 == report["submitted_words"] + report["retained_words"]
        and rec["ctas"] == report["submitted_ctas"] + report["retained_ctas"]
        and rec["groups"] == report["submitted"] + report["retained"]
        and all(
            not c.legacy and 3 * c.graph + c.layer == layer.index for c in layer.cases
        ),
        "unconserved replay",
    )
    for mode, indices in cuts:
        cases = tuple(layer.cases[i] for i in indices)
        need(all(stats.path(c) == mode for c in cases), "wrong program")
        selected.append((mode, cases))
    return tuple(selected), report


def observe(layers, scope):
    limit = LIMITS[scope]
    need(len(layers) == limit[0], "incomplete population")
    rows = []
    total = Counter()
    for i, layer in enumerate(layers):
        need(layer.index == i, "reordered graph")
        selected, claim = groups(layer, scope)
        report = layer.record()
        total.update(claim)
        total["unchanged_layers"] += int(not selected)
        order = [
            [mode, len(cases), sha(b"".join(c.header() for c in cases))]
            for mode, cases in selected
        ]
        rows.append({"layer": report, "proposed": claim, "order": sha(encode(order))})
    keys = ("batches", "submitted_words", "submitted", "changed", "changed_words")
    need(tuple(total[k] for k in keys) == limit[1:], "unregistered volume")
    if scope == PRIMARY:
        first = Counter()
        for r in rows[:9]:
            first.update(r["proposed"])
        need(
            [first[k] for k in keys] == [267, 8110080, 3036, 424, 1508352]
            and first["retained"] == total["retained"] == 0
            and sum(r["proposed"]["submitted_words"] for r in rows[:66]) == 38756352,
            "lost original mixed pair or repeat",
        )
    else:
        need(
            total["unchanged_layers"] == 32
            and total["submitted_words"] + total["retained_words"] == 87220224
            and total["submitted_ctas"] + total["retained_ctas"] == 410808,
            "lost proof of prior involvement",
        )
    return {
        "scope": scope,
        "rows": rows,
        "totals": dict(total),
        "order": sha(encode(rows)),
        "performance": None,
        "device": False,
        "grant": False,
        "service": False,
    }
