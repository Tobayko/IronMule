"""Synthetic adversarial examples for the post-run reviewer."""

import json
import zlib

import pytest

from ironmule import expert_tiles
from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_coverage595_ledger as ledger

geometry = ledger.geometry


def test_same_number_of_labels_and_same_widths_do_not_prove_same_addresses():
    # Keep eight experts at width 17 but never address the first bank
    # of expert zero in the alternative. Counts by width stay identical.
    a = bytes(range(8)) * 17
    b = bytes(range(1, 9)) * 17
    left, right = map(expert_tiles.from_ranks, (a, b))
    table, jobs = geometry.design(left)
    changed, foreign = geometry.design(right)

    def total(records):
        return sorted(v for r in records for v in r["widths"])

    widths = total(jobs)
    assert widths == total(foreign)
    assert table != changed
    assert [v["carries"] for v in jobs if v["kind"] == "single"] != [
        v["carries"] for v in foreign if v["kind"] == "single"
    ]
    identity = {
        "n": 17,
        "index": 0,
        "layer": 0,
        "map": sha(encode(list(left))),
        "ids": sha(a),
    }
    producer = identity | {
        "hardware": False,
        "table": table,
        "empty": widths.count(0),
        "grouped": widths.count(9),
    }
    layout = {
        "index": 0,
        "assigned": 136,
        "layer": 0,
        "idle": producer["empty"],
        "pairs": producer["grouped"],
        "widths": [widths.count(x) for x in range(17)],
    }
    assert geometry.validate(left, producer, identity, layout, jobs) == sha(
        encode(jobs)
    )
    swapped = [
        r if r["kind"] == "pair" else {**r, "carries": s["carries"]}
        for r, s in zip(jobs, foreign, strict=True)
    ]
    with pytest.raises(ValueError):
        geometry.validate(left, producer, identity, layout, swapped)
    with pytest.raises(ValueError):
        geometry.validate(left, producer | {"table": changed}, identity, layout, jobs)


def test_late_or_reordered_progress_cannot_be_hidden_by_correct_final_sum():
    counts = [1] * 256
    frames = [[j, j, j + 1] for j in range(16, 257, 16)]
    ledger.direct.progress(counts, frames, 260)
    for row in ([32, 16, 17], [16, 18, 17], [16, 16, 33], [16, 16, True]):
        with pytest.raises(ValueError):
            ledger.direct.progress(counts, [row, *frames[1:]], 260)
    with pytest.raises(ValueError):
        ledger.direct.progress(counts, frames, 257)


def test_no_ambiguous_or_excessive_public_receipts():
    rows = [{"stamp": "c" * 64, "n": 1}]
    wire = zlib.compress(encode(rows))
    assert ledger.chunk({"x": wire}, "x") == rows
    for data in (
        wire + wire,
        wire[:-2],
        zlib.compress(json.dumps(rows).encode()),
        zlib.compress(b'[{"n":1,"n":1}]'),
        zlib.compress(encode(rows * 65)),
        zlib.compress(b'["' + b"a" * (1 << 20) + b'"]'),
    ):
        with pytest.raises(ValueError):
            ledger.chunk({"x": data}, "x")
