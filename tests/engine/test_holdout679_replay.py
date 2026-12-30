"""Exercise the actual V652 geometry through the V677 JSON ingress."""

import json

import pytest

from ironmule import expert_table
from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_holdout679_replay as judge


def test_freeze_histogram_without_coercions_or_incomplete_arrays():
    rows = [1] * 16 + [0] * 240
    result = judge.histogram(rows)
    assert type(result) is tuple and result == tuple(rows)
    rows[0] = 0
    assert result[0] == 1
    for bad in [
        None,
        result,
        dict.fromkeys(range(256), 1),
        bytes(result),
        list(result)[:-1],
        list(result) + [0],
        rows,
        [2] * 7 + [0] * 249,
        [3, 1] + [2] * 6 + [0] * 248,
        [513] * 8 + [0] * 248,
        *[[v] + list(result)[1:] for v in (True, 1.0, "1", -7, False, None)],
    ]:
        with pytest.raises(ValueError):
            judge.histogram(bad)


def test_carries_order_and_layer_ownership_through_typed_json_boundary():
    batch = judge.batch
    counts = (2,) * 8 + (0,) * 248
    h = json.loads(encode(list(counts)))
    table = sha(
        b"".join(
            expert_table.ROW.pack(
                e, lo, hi, expert_table.word(batch.geometry.LAYOUT, e, max(d, 0))
            )
            for e, lo, hi, d in expert_table.reference(counts)
        )
    )
    hist, jobs = batch.geometry.physical(counts, batch.core.corpus.PRIMARY, table)
    assert hist[0] == 250 and hist[2] == 8
    for i, job in enumerate(jobs):
        job["order"] = sha(encode(i))
    identity = {"n": 2, "index": 0, "ids": sha(b"ids"), "map": sha(encode(h))}
    writer = dict(
        **identity, empty=250, grouped=0, hardware=False, metrics={}, table=table
    )
    layer = {
        "index": 0,
        "graph": 0,
        "layer": 0,
        "widths": hist,
        "groups": 258,
        "pairs": 0,
        "idle": 250,
        "assigned": 16,
        "ctas": 2064,
    }
    expected = {
        "submitted": 258,
        "submitted_ctas": 2064,
        "submitted_words": 16384,
        "retained": 0,
        "retained_ctas": 0,
        "retained_words": 0,
        "changed": 0,
        "changed_words": 0,
        "batches": len(jobs),
    }
    row = {
        "layer": layer,
        "identity": identity,
        "writer": {"tagged": writer},
        "expected": expected,
        "order": sha(encode([[x["kind"], len(x["widths"]), x["order"]] for x in jobs])),
    }
    with pytest.raises(ValueError, match="invalid expert tile plan"):
        batch.reconstruct(h, row, jobs)
    result = judge.recover(h, row, jobs)
    assert result == batch.reconstruct(counts, row, jobs)
    assert result == sha(
        encode([{k: v for k, v in item.items() if k != "order"} for item in jobs])
    )
    for values, doc, plan in [
        (h[1:] + h[:1], row, jobs),
        (h, row | {"layer": layer | {"layer": 1}}, jobs),
        (h, row, jobs[1:] + jobs[:1]),
        (h, row, [jobs[0] | {"carries": sha(b"bad")}, *jobs[1:]]),
    ]:
        with pytest.raises(ValueError):
            judge.recover(values, doc, plan)
