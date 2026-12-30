"""Commit every byte of one deterministic J8 differential trial before execution."""

import hashlib

from ironmule._experience_store import encode, sha

from . import dream_occupancy651_corpus as corpus
from .dream_match import need
from .dream_pairs494_counters import digest, same

trace = corpus.stats
old = trace.forecast.registry.fore
codes = trace.codes
READER = corpus.reader
N = 246
COUNT = 2678
COLUMNS = 56892
WORDS = 58257408
SIDE = trace.HEADER.size
KERNEL = trace.ir.VIEW


def sizes(row):
    need(
        type(row) is dict
        and set(row)
        == {
            "scope",
            "index",
            "ordinal",
            "kind",
            "order",
            "widths",
            "vectors",
            "size",
            "ctas",
            "words",
            "bytes",
            "carries",
            "answers",
            "stdout",
        },
        "unknown descriptors",
    )
    scope = row["scope"]
    widths = row["widths"]
    image = row["kind"]
    need(
        type(scope) is str
        and scope in corpus.LIMITS
        and type(image) is str
        and image in KERNEL
        and type(widths) is list
        and 0 < len(widths) <= 12
        and all(
            type(w) is int
            and trace.BOUND.mode(w, False) == image
            and (scope == corpus.PRIMARY or w in (3, 4))
            for w in widths
        ),
        "wrong selection",
    )
    blocks = len(widths) * (16 if image == "pair" else 8)
    inputs = (
        8
        + len(widths) * READER.DESCRIPTOR.size
        + sum(2 * READER.direct.SLAB + READER.QUANTIZED * w for w in widths if w)
    )
    count = sum(widths) * 1024
    first, last = (0, 2374) if scope == corpus.PRIMARY else (2374, COUNT)
    need(
        all(
            type(row[k]) is int
            for k in ("index", "ordinal", "words", "ctas", "size", "bytes")
        )
        and row["index"] in range(corpus.LIMITS[scope][0])
        and first <= row["ordinal"] < last
        and row["words"] == count
        and row["ctas"] == blocks
        and row["size"] == inputs < 16 << 20
        and row["bytes"]
        == blocks * (SIDE + KERNEL[image] * trace.SITE.size) + 4 * count
        < 8 << 20
        and all(
            digest(row[k]) for k in ("order", "vectors", "answers", "stdout", "carries")
        ),
        "unrecognized command charge",
    )


def identity(scope, index, ordinal, kind, cases):
    need(
        type(cases) is tuple
        and 0 < len(cases) <= 12
        and all(
            c.graph * 3 + c.layer == index
            and not c.legacy
            and trace.path(c) == kind
            and c.n == cases[0].n
            for c in cases
        ),
        "wrong graph or view",
    )
    return {
        "scope": scope,
        "index": index,
        "ordinal": ordinal,
        "kind": kind,
        "order": sha(b"".join(c.header() for c in cases)),
        "widths": [c.width for c in cases],
    }


def stream(table, cases, answers, observed=None):
    need(
        type(answers) is tuple
        and len(cases) == len(answers) > 0
        and (observed is None or type(observed) is bytes),
        "invalid result set",
    )
    payload = hashlib.sha256()
    carries = hashlib.sha256()
    values = hashlib.sha256()
    offset = words = blocks = 0
    positions = []
    for c, answer in zip(cases, answers, strict=True):
        kind = trace.path(c)
        need(type(answer) is bytes and len(answer) == 4096 * c.width, "wrong truth")
        for i in range(16 if kind == "pair" else 8):
            body = trace.expected(table, c, i)
            need(
                len(body) == SIDE + KERNEL[kind] * trace.SITE.size, "wrong page length"
            )
            stop = offset + len(body)
            if observed is not None:
                need(observed[offset:stop] == body, "incorrect counters or carries")
            payload.update(body)
            carries.update(body[codes.START : codes.STOP])
            offset = stop
            blocks += 1
        stop = offset + len(answer)
        if observed is not None:
            need(observed[offset:stop] == answer, "incorrect model output")
        values.update(answer)
        payload.update(answer)
        words += len(answer) // 4
        positions.append((offset, stop))
        offset = stop
    need(observed is None or len(observed) == offset, "unexpected response length")
    return {
        "bytes": offset,
        "ctas": blocks,
        "words": words,
        "answers": values.hexdigest(),
        "carries": carries.hexdigest(),
        "stdout": payload.hexdigest(),
    }, tuple(positions)


def blueprint(table, scope, index, ordinal, kind, cases, answers, packet):
    need(type(packet) is bytes and len(packet) < 16 << 20, "bad input batch")
    ident = identity(scope, index, ordinal, kind, cases)
    response, _ = stream(table, cases, answers)
    plan = ident | {"vectors": sha(packet), "size": len(packet)} | response
    sizes(plan)
    return plan


def audit(table, cases, answers, observed, plan):
    sizes(plan)
    need(
        type(observed) is bytes
        and len(observed) == plan["bytes"]
        and sha(observed) == plan["stdout"],
        "uncommitted worker output",
    )
    ident = identity(plan["scope"], plan["index"], plan["ordinal"], plan["kind"], cases)
    response, slices = stream(table, cases, answers, observed)
    same(
        ident | response,
        {k: v for k, v in plan.items() if k not in ("size", "vectors")},
    )
    return slices


def order(groups):
    """Cover both corpora, including explicit zero-work layers in the latter."""
    need(type(groups) is list and len(groups) == N, "missing layers")
    next_index = 0
    samples = blocks = inputs = outputs = zero = 0
    for i, items in enumerate(groups):
        scope, index = (corpus.PRIMARY, i) if i < 87 else (corpus.TRANSFER, i - 87)
        need(type(items) is list and (items or i >= 87), "lost original observations")
        zero += int(not items)
        for row in items:
            sizes(row)
            need(
                row["index"] == index
                and row["scope"] == scope
                and row["ordinal"] == next_index,
                "wrong command order",
            )
            samples += row["words"]
            blocks += row["ctas"]
            inputs += row["size"]
            outputs += row["bytes"]
            next_index += 1
        if i in (8, 65, 86):
            first = {8: (267, 8110080), 65: (1816, 38756352), 86: (2374, 48144384)}
            need((next_index, samples) == first[i], "mixed group disappeared")
    need(
        next_index == COUNT
        and samples == WORDS == 1024 * COLUMNS
        and blocks == 247944
        and zero == 32,
        "different commitments",
    )
    return {
        "commands": next_index,
        "layers": N,
        "unaffected": zero,
        "words": samples,
        "blocks": blocks,
        "in_bytes": inputs,
        "out_bytes": outputs,
        "sequence": sha(encode(groups)),
    }
