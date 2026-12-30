"""Estimate narrow tile opportunities with cross-prompt validation. No timing model."""

import json
from collections import Counter
from fractions import Fraction

from ironmule._experience_store import encode, sha

from . import dream_segment_branch as branch
from .dream_match import need

p = branch.p
PARENT = "003213b9eacb1c149bc9eb494cddddd0b5b844437fe847f22a56037591497a00"
PIN = branch.memory.prior.PINS["reader.json"]


def table(ids):
    """Match the native seam and tail convention and independently check every slot."""
    need(
        type(ids) is bytes
        and len(ids) in (208, 440, 2384)
        and all(len(set(ids[i : i + 8])) == 8 for i in range(0, len(ids), 8)),
        "bad top eight",
    )
    width = 16 if len(ids) == 2384 else 8
    seams = len(ids) // width
    counts = Counter(ids)
    tiles = [None] * (seams + 256)
    expected = Counter()
    pos = 0
    for expert in range(256):
        count = counts[expert]
        end = pos + count
        whole, tail = divmod(count, width)
        expected[width] += whole
        if tail:
            expected[tail] += 1
        while min(pos + width, end) > (boundary := (pos + width - 1) // width) * width:
            stop = min(end, pos + width)
            need(tiles[boundary] is None, "seam collision")
            tiles[boundary] = [expert, pos, stop, 0]
            pos = stop
        tiles[seams + expert] = [expert, pos, end, 0]
        pos = end
    order = sorted(range(len(ids)), key=ids.__getitem__)
    check = []
    sizes = Counter()
    for expert, start, end, pad in tiles:
        need(
            0 <= start <= end <= len(ids)
            and end - start <= width
            and pad == 0
            and all(ids[x] == expert for x in order[start:end]),
            "owner or interval",
        )
        check.extend(order[start:end])
        sizes[end - start] += 1
    need(
        sorted(check) == list(range(len(ids)))
        and all(sizes[j] == expected[j] for j in range(1, width + 1)),
        "lost slots or different widths",
    )
    return tiles, [sizes[i] for i in range(width + 1)]


def ids(streams):
    need(
        len(streams) == 2 and all(len(s["calls"]) == 1 for s in streams),
        "split or missing prompt",
    )
    calls = sorted((s["calls"][0] for s in streams), key=lambda c: c["slot"])
    need(
        [c["slot"] for c in calls] == [0, 1]
        and all(len(c["trace"]["layers"]) == 3 for c in calls),
        "slots or layers",
    )
    return [
        [bytes.fromhex(layer["ids"]) for layer in c["trace"]["layers"]] for c in calls
    ]


def copy(streams):
    a, b = ids(streams)
    need(all(len(x) == 1192 for x in a + b), "wrong width")
    return [x + y for x, y in zip(a, b, strict=True)]


def sample(hist):
    need(
        len(hist) == 17
        and all(type(n) is int and n >= 0 for n in hist)
        and sum(hist) == 405
        and sum(i * n for i, n in enumerate(hist)) == 2384,
        "bad tile counts",
    )
    return [sum(hist[1:9]), sum(hist[1:])]


def fit(rows):
    need(
        rows
        and all(
            len(pair) == 3
            and all(
                type(k) is type(n) is int and 0 <= k <= n and 0 < n <= 405
                for k, n in pair
            )
            for pair in rows
        ),
        "bad training",
    )
    flat = [z for pair in rows for z in pair]

    def prob(group):
        return Fraction(1 + sum(k for k, _ in group), 2 + sum(n for _, n in group))

    return {
        "layer": [prob(g) for g in zip(*rows, strict=True)],
        "pooled": [prob(flat)] * 3,
        "half": [Fraction(1, 2)] * 3,
    }


def loss(row, scores):
    """Brier loss per prompt pair, not an independence assumption on tiles."""
    need(
        len(row) == len(scores) == 3 and all(0 <= q <= 1 for q in scores),
        "invalid scores",
    )
    return sum(
        k * (1 - q) ** 2 + (n - k) * q**2 for (k, n), q in zip(row, scores, strict=True)
    ) / sum(n for _, n in row)


def forecast(rows):
    need(len(rows) == 2, "unseen pair required")
    folds = [
        {k: loss(rows[1 - i], v) for k, v in fit([rows[i]]).items()} for i in (0, 1)
    ]
    model = (
        "layer"
        if all(f["layer"] < min(f["pooled"], f["half"]) for f in folds)
        else "pooled"
    )
    estimates = fit(rows)
    order = sorted(range(3), key=lambda b: (-estimates[model][b], b))
    return {
        "rows": rows,
        "scores": {k: list(map(str, v)) for k, v in estimates.items()},
        "folds": [{k: str(v) for k, v in f.items()} for f in folds],
        "model": model,
        "diagnostic_order": order,
        "try_width": all(all(k > 0 for k, _ in pair) for pair in rows),
        "speed_prediction": None,
    }


def predict(edge, raw):
    need(
        sha(encode(edge)) == PARENT
        and sha(raw) == PIN
        and edge["next"]["target"] == "full_prompt_projection_controls"
        and not edge["next"]["split"]
        and not edge["next"]["execute"]
        and not edge["next"]["allow_payment"],
        "unverified prior",
    )
    rows = {tuple(x["key"]): x["streams"] for x in json.loads(raw)}
    return forecast(
        [
            [sample(table(x)[1]) for x in copy(rows["copy", i, i, "stock", 0])]
            for i in range(2)
        ]
    )


def proposal(db):
    records = [
        p.plan.record(db, name)
        for name in (
            "segment_branch",
            "segment_lesson",
            "segment_evidence",
            "router_evidence",
        )
    ]
    edge, lesson, proof, old = records
    need(
        all(records)
        and edge["dependencies"] == [lesson["id"], proof["id"]]
        and lesson["dependencies"][0] == proof["id"]
        and old["id"] in proof["dependencies"],
        "unlinked prior",
    )
    return [v["id"] for v in records], predict(
        edge["payload"], db.read_artifact(old["id"], "reader.json")
    )
