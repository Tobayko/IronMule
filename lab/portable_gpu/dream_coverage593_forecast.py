"""Precommit the exact response of every live and idle expert group.

Build digests before worker execution, from the direct numerical oracle,
the fixed per-site templates and independent carry arithmetic. A later
worker cannot change the reference, observables or selection.
"""

import hashlib
from collections import Counter

import numpy as np

from ironmule._experience_store import sha

from . import dream_coverage591_routes as assignment
from . import dream_coverage591_signature as codes
from .dream_match import need
from .dream_pairs494_counters import same

reader = assignment.reader
SLOT_BYTES = 4096
FIELDS = (
    "issued",
    "enabled",
    "lanes",
    "global_input",
    "global_output",
    "shared_read",
    "shared_write",
)
KIND = assignment.KINDS


def prices(templates, rows):
    """Recount the data-independent part directly from the instruction log."""
    result = {}
    for width in range(17):
        subtotal = Counter()
        kind = "single" if width <= 8 else "pair"
        sides = 1 + int(width > 8)
        for side in range(sides):
            head, tail = templates[kind, width, side]
            data = head + bytes(codes.CARRIES.size) + tail
            need(
                len(data) == codes.HEADER + codes.SITES[kind] * codes.trace.SITE.size,
                "wrong trace extent",
            )
            *values, mask, late = codes.trace.HEADER.unpack_from(data)
            stats = dict(zip(codes.trace.source.legacy.COUNTERS, values, strict=True))
            turns, lanes, warps, issued = map(
                sum,
                zip(*codes.trace.SITE.iter_unpack(data[codes.HEADER :]), strict=True),
            )
            need(
                not late
                and turns == stats["visits"]
                and lanes == stats["lanes"]
                and any(mask),
                "changed instruction ledger",
            )
            moves = stats["left"] + stats["right"]
            bill = {
                "issued": issued,
                "enabled": warps,
                "lanes": lanes,
                "global_input": 4 * (stats["descriptors"] + stats["id_loads"])
                + 16 * (moves + stats["headers"] - stats["masked"]),
                "global_output": 4 * stats["outputs"],
                "shared_read": 4 * (stats["payload"] + stats["id_reads"]),
                "shared_write": 4 * stats["id_stores"] + 16 * moves,
            }
            subtotal.update({k: v * 8 for k, v in bill.items()})
        same(dict(subtotal), {k: rows[width]["trial"]["summary"][k] for k in FIELDS})
        result[width] = dict(subtotal)
    return result


def accounting(widths, table, writer, expected):
    need(
        len(widths) == 17
        and set(table) == set(range(17))
        and set(writer) == set(FIELDS),
        "missing work",
    )
    read = {k: sum(n * table[i][k] for i, n in enumerate(widths)) for k in FIELDS}
    need(
        all(type(v) is int and v >= 0 for v in [*writer.values(), *widths]),
        "invalid issued work",
    )
    total = {k: read[k] + writer[k] for k in FIELDS}
    same(total, expected)
    return {"reader": read, "writer": writer, "combined": total}


def truth(cases, expected):
    need(type(cases) is tuple and 1 <= len(cases) <= assignment.BATCH, "bad batch")
    need(
        type(expected) is np.ndarray
        and expected.shape == (cases[0].n * 8, 1024)
        and expected.dtype == np.dtype("<f4"),
        "wrong plane order",
    )
    answers = []
    seen = set()
    for c in cases:
        c.header()
        need(
            c.n == cases[0].n
            and c.layer == cases[0].layer
            and c.graph == cases[0].graph
            and c.label() == cases[0].label()
            and not c.legacy
            and seen.isdisjoint(c.labels)
            and len({x // 8 for x in c.labels}) == c.width,
            "mixed batch",
        )
        seen.update(c.labels)
        rows = expected[list(c.labels)]
        need(
            rows.shape == (c.width, 1024) and np.isfinite(rows).all(),
            "invalid reference value",
        )
        answers.append(rows.tobytes())
    return tuple(answers)


def vectors(cases, q, read):
    n = cases[0].n
    need(
        q.shape == (n, 16, 144) and q.dtype == np.dtype("u1"), "wrong packed activation"
    )
    rows = []
    for c in cases:
        need(
            c.n == n and c.label() == cases[0].label() and not c.legacy,
            "malformed invocation",
        )
        data = c.header()
        if c.width:
            planes = read(c.e)
            need(
                type(planes) is tuple
                and len(planes) == 2
                and all(
                    type(v) is bytes and len(v) == reader.direct.SLAB for v in planes
                ),
                "invalid projection",
            )
            ranks = [label // 8 for label in c.labels]
            need(len(set(ranks)) == c.width, "duplicate expert within a token")
            # Device indexing uses [quantization slab][sorted column][byte].
            data += b"".join(planes) + q[ranks].transpose(1, 0, 2).tobytes()
        rows.append(data)
    return reader.batch(rows)


def expected(templates, cases, answers):
    """Predict all bytes, including late loads, idle CTAs and both planes."""
    need(
        len(cases) == len(answers) and 1 <= len(cases) <= assignment.BATCH,
        "incomplete predictions",
    )
    h = hashlib.sha256()
    wraps = hashlib.sha256()
    result = hashlib.sha256()
    ctas = words = extent = 0
    for case, answer in zip(cases, answers, strict=True):
        for j in range(16 if case.width > 8 else 8):
            head, carry, tail = codes.block_signature(templates, case, j)
            h.update(head)
            h.update(carry)
            h.update(tail)
            wraps.update(carry)
            ctas += 1
            extent += len(head) + len(carry) + len(tail)
        need(
            type(answer) is bytes and len(answer) == SLOT_BYTES * case.width,
            "wrong response extent",
        )
        h.update(answer)
        result.update(answer)
        extent += len(answer)
        words += len(answer) // 4
    return {
        "ctas": ctas,
        "words": words,
        "bytes": extent,
        "carries": wraps.hexdigest(),
        "answers": result.hexdigest(),
        "stdout": h.hexdigest(),
    }


def blueprint(templates, index, ordinal, kind, cases, answers, payload):
    need(
        type(index) is int
        and index >= 0
        and type(ordinal) is int
        and ordinal >= 0
        and kind in KIND
        and all(c.graph * 3 + c.layer == index and c.label() == kind for c in cases),
        "mixed graph",
    )
    return dict(
        index=index,
        ordinal=ordinal,
        kind=kind,
        order=sha(b"".join(c.header() for c in cases)),
        widths=[c.width for c in cases],
        vectors=sha(payload),
        size=len(payload),
        **expected(templates, cases, answers),
    )


def audit(templates, cases, answers, observation, plan):
    """Also compare all actual words directly and return scatterable slices."""
    need(
        type(observation) is bytes
        and len(observation) == plan["bytes"]
        and len(cases) == len(answers)
        and plan["order"] == sha(b"".join(c.header() for c in cases))
        and plan["widths"] == [c.width for c in cases],
        "mismatched observable",
    )
    offsets = []
    wrap = hashlib.sha256()
    result = hashlib.sha256()
    cursor = ctas = words = 0
    for case, truth_ in zip(cases, answers, strict=True):
        kind = case.label()
        need(
            kind == plan["kind"]
            and 3 * case.graph + case.layer == plan["index"]
            and len(truth_) == SLOT_BYTES * case.width,
            "reordered sample",
        )
        count = 16 if kind == "pair" else 8
        stop = (
            cursor + (codes.HEADER + codes.SITES[kind] * codes.trace.SITE.size) * count
        )
        wrap.update(codes.check(templates, case, observation[cursor:stop]))
        cursor = stop + len(truth_)
        actual = observation[stop:cursor]
        need(actual == truth_, "preactivation mismatch")
        offsets.append((stop, cursor))
        result.update(actual)
        ctas += count
        words += len(actual) // 4
    need(
        cursor == len(observation)
        and ctas == plan["ctas"]
        and words == plan["words"]
        and wrap.hexdigest() == plan["carries"]
        and result.hexdigest() == plan["answers"]
        and sha(observation) == plan["stdout"],
        "response disagrees with precommitment",
    )
    return tuple(offsets)
