"""Check unfitted CPU cohorts without opening any weights or capturing actual model outputs."""

from copy import deepcopy

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_holdout661_routes as routes
from lab.portable_gpu import dream_holdout661_verify as check


def mark(v):
    return [v, v, 2 * v, v + 1, v + 2]


def records():
    doc = {"records": [], "tokenization": [mark(5), mark(12)]}
    for k, shape in enumerate(check.LENGTHS):
        old = check.ARRIVING.get(k, 0)
        data = [
            sha(encode(["pick", k - 1, j])) if j < old else sha(encode(["input", k, j]))
            for j in range(len(shape))
        ]
        marks = [mark(100 + 100 * k + 10 * i) for i in range(7)]
        doc["records"].append(
            {
                "lengths": shape,
                "inputs": data,
                "output": [
                    [sha(encode([k, j])), sha(encode(["pick", k, j]))]
                    for j in range(len(shape))
                ],
                "offsets": (check.LENGTHS[k - 1] if old else [])
                + [0] * (len(shape) - old),
                "calls": [marks[3][-1], marks[4][0]],
                "marks": marks,
                "frames": [],
            }
        )
    return {
        "begin": {"start": 1},
        "end": {"stamp": 2201, "monitor": {"elapsed_ns": 2200}},
        "doc": doc,
    }


def test_later_arrivals_use_the_earlier_outputs_once_and_in_order():
    base = records()
    _, frames, unique, clocks = check._receipts(base, "A", 2200)
    assert not frames and len(unique) == 144
    assert clocks["observed_calls"]["phases_wall_ns"] == dict.fromkeys(
        check.PHASES, 160
    )
    assert len(check.LENGTHS) == 20 and len(check.ARRIVING) == 5
    assert [routes.widths(r) for r in check.LENGTHS] == list(check.WIDTHS)
    assert sum(map(len, check.WIDTHS)) == 37 and sum(map(sum, check.WIDTHS)) == 2831
    assert [check.ARRIVING[k] for k in sorted(check.ARRIVING)] == [7, 10, 2, 5, 9]
    for k, old in check.ARRIVING.items():
        for j in range(old):
            for field, bad in (("offsets", 0), ("inputs", sha(b"x"))):
                doc = deepcopy(base)
                doc["doc"]["records"][k][field][j] = bad
                with pytest.raises(ValueError):
                    check._receipts(doc, "A", 2200)


def test_moved_native_call_or_unreported_probe_invalidates_clocks():
    for field in (
        "token",
        "native",
        "cpu",
        "overlap",
        "retry",
        "batch",
        "frame",
        "same",
    ):
        job = records()
        doc = job["doc"]
        a, b = doc["records"][:2]
        if field == "token":
            doc["tokenization"][0][0] = 1
        if field == "native":
            b["calls"][0] -= 1
        if field == "cpu":
            b["marks"][4][2] = 0
        if field == "overlap":
            b["marks"][0][0] = 160
        if field == "retry":
            doc["records"].insert(1, deepcopy(a))
        if field == "batch":
            b["marks"].pop(1)
        if field == "frame":
            b["frames"].append({})
        if field == "same":
            b["inputs"][0] = a["inputs"][1]
        with pytest.raises(ValueError):
            check._receipts(job, "AA", 2200)


def test_split_must_match_each_exhausted_run_of_adjacent_slots():
    assert routes.cuts([35, 43, 23, 29]) == [
        (0, 4, 23),
        (0, 2, 12),
        (1, 2, 8),
        (3, 4, 6),
    ]
    for k, sizes in enumerate(check.WIDTHS):
        layers = dict.fromkeys(("routes", "values", "gate", "up"), sha(encode(k)))
        frames = [{"columns": n, "layers": [layers] * 3} for n in sizes]
        assert len(list(check._frames({"frames": frames}, "B", k))) == 3 * len(sizes)
        if len(frames) > 1:
            frames[0]["columns"] += 1
            frames[-1]["columns"] -= 1
            with pytest.raises(ValueError):
                list(check._frames({"frames": frames}, "B", k))
