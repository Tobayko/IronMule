"""Bind the transferred compact-counter forecast to actual captured operands."""

import hashlib
from collections import Counter

from ironmule import expert_dispatch_batches as batches
from ironmule._experience_store import encode, sha

from . import dream_tensor636_trace as stats

# Load the shared site decoder before the historical two-image forecast.
# isort: split
from . import dream_coverage593_forecast as fore
from .dream_match import need
from .dream_pairs494_counters import same

N = 159
Q = 4188
WORDS = 87220224
SLICES = 410808
FIELDS = fore.FIELDS
truth = fore.truth
vectors = fore.vectors
ir = stats.ir
codes = stats.codes
PRICES = "00acd30ef67e43d7cce7dc00b219b6fc60d87efaae56e4558bf7063917d9ef7e"
BINARY = "07da50b8f6f02ea17d30c12beeefc788cff7aa9e3ffbcc2d8b4dcd994b91049a"


def prices(templates, calibration):
    need(sha(encode(calibration)) == PRICES, "unproven price")
    keys = {
        tuple(row["key"]): (row["head"], row["tail"])
        for row in calibration["signatures"]
    }
    need(
        len(templates) == len(keys) == 34 and set(keys) == set(templates),
        "lost counter control",
    )
    table = {}
    for (name, width, side), (head, tail) in sorted(templates.items()):
        need((sha(head), sha(tail)) == keys[name, width, side], "counter changed")
        mode = stats.carry.mode(width, name == "legacy")
        note = head + bytes(codes.CARRIES.size) + tail
        cost = stats.prior.cost(note, ir.VIEW[mode])
        if name == "legacy":
            need(side == 0, "legacy pair")
            same(
                {k: 8 * v for k, v in cost.items()},
                {
                    k: calibration["outcomes"][name + str(width)]["current"][k]
                    for k in FIELDS
                },
            )
        else:
            table.setdefault(width, Counter()).update(
                {k: 8 * v for k, v in cost.items()}
            )
    result = {}
    for width in range(17):
        current = calibration["outcomes"][
            ("pair" if width > 8 else "single") + str(width)
        ]["current"]
        result[width] = dict(table[width])
        same(result[width], {k: current[k] for k in FIELDS})
    return result


def group(layer, record):
    same(layer.record(), record)
    widths = tuple(c.width for c in layer.cases)
    sets = tuple(batches.partition(widths))
    need(batches.reconcile(widths, sets) == record["ctas"], "detached block")
    return tuple((name, tuple(layer.cases[i] for i in keys)) for name, keys in sets)


def descriptor(index, ordinal, kind, cases):
    need(
        type(index) is int
        and index in range(N)
        and type(ordinal) is int
        and ordinal in range(Q)
        and kind in batches.IMAGES
        and type(cases) is tuple
        and 0 < len(cases) <= batches.LIMIT
        and all(
            c.graph * 3 + c.layer == index
            and not c.legacy
            and stats.path(c) == kind
            and c.n == cases[0].n
            for c in cases
        ),
        "different route or layer",
    )
    return {
        "index": index,
        "ordinal": ordinal,
        "kind": kind,
        "order": sha(b"".join(c.header() for c in cases)),
        "widths": [c.width for c in cases],
    }


def stream(table, kind, cases, answers, observed=None):
    """Hash and optionally compare the complete output including every site."""
    need(
        len(cases) == len(answers) > 0
        and (observed is None or type(observed) is bytes),
        "bad invocation",
    )
    response = hashlib.sha256()
    wraps = hashlib.sha256()
    results = hashlib.sha256()
    blocks = extent = words = 0
    slices = []
    for c, answer in zip(cases, answers, strict=True):
        need(
            stats.path(c) == kind
            and type(answer) is bytes
            and len(answer) == fore.SLOT_BYTES * c.width,
            "wrong sample or length",
        )
        for j in range(16 if kind == "pair" else 8):
            row = stats.expected(table, c, j)
            need(
                len(row) == stats.HEADER.size + ir.VIEW[kind] * stats.SITE.size,
                "wrong view",
            )
            stop = extent + len(row)
            if observed is not None:
                need(row == observed[extent:stop], "unexpected counter or carry")
            response.update(row)
            wraps.update(row[codes.START : codes.STOP])
            extent = stop
            blocks += 1
        stop = extent + len(answer)
        if observed is not None:
            need(answer == observed[extent:stop], "wrong fused value")
        results.update(answer)
        response.update(answer)
        words += len(answer) // 4
        slices.append((extent, stop))
        extent = stop
    need(observed is None or extent == len(observed), "trailing or incomplete response")
    return {
        "ctas": blocks,
        "words": words,
        "bytes": extent,
        "carries": wraps.hexdigest(),
        "answers": results.hexdigest(),
        "stdout": response.hexdigest(),
    }, tuple(slices)


def blueprint(templates, index, ordinal, kind, cases, answers, payload):
    row = descriptor(index, ordinal, kind, cases)
    predicted, _ = stream(templates, kind, cases, answers)
    return row | {"vectors": sha(payload), "size": len(payload)} | predicted


def audit(templates, cases, answers, observation, plan):
    need(
        type(observation) is bytes
        and len(observation) == plan["bytes"]
        and sha(observation) == plan["stdout"],
        "response disagrees with precommitment",
    )
    detail = descriptor(plan["index"], plan["ordinal"], plan["kind"], cases)
    actual, slices = stream(templates, plan["kind"], cases, answers, observation)
    same(
        detail | actual, {k: v for k, v in plan.items() if k not in ("size", "vectors")}
    )
    return slices
