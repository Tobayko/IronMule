"""Falsify the held workload contract before opening any model captures."""

from copy import deepcopy
from itertools import product

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_frontier571_routes as routes
from lab.portable_gpu import dream_frontier571_verify as check


def test_separated_slots_do_not_form_a_fictitious_combined_graph():
    assert routes.cuts([12, 3, 7, 9]) == [(0, 4, 3), (0, 1, 9), (2, 4, 4), (3, 4, 2)]
    assert routes.widths([55, 26]) == [52, 29]
    assert routes.widths([1] * 7 + [13] * 9) == [16, 108]
    assert [routes.widths(lengths) for lengths in check.LENGTHS] == list(check.WIDTHS)
    for case in ([], [1], [1, 2], [True, 4], [12, -1], [256, 1], [2] * 17):
        with pytest.raises(ValueError):
            routes.widths(case)


def test_native_partition_consumes_each_position_once():
    for shape in product((2, 6, 12, 16), repeat=5):
        handed = [0] * 5
        for first, end, depth in routes.cuts(list(shape)):
            active = [i for i, n in enumerate(shape) if handed[i] != n]
            assert active[0] == first and all(i in active for i in range(first, end))
            assert end == 5 or end not in active
            for i in range(first, end):
                handed[i] += depth
                assert handed[i] <= shape[i]
            assert any(handed[k] == shape[k] for k in range(first, end))
        assert tuple(handed) == shape


def records():
    def token(k, j):
        return sha(encode(["pick", k, j]))

    rows = []
    for k, shape in enumerate(check.LENGTHS):
        old = check.ARRIVING.get(k, 0)
        data = [
            token(k - 1, j)
            if j < old
            else sha(encode(["input", k, j if k < 21 else 0]))
            for j in range(len(shape))
        ]
        rows.append(
            {
                "lengths": shape,
                "inputs": data,
                "output": [
                    [sha(encode([k, j])), token(k, j)] for j in range(len(shape))
                ],
                "offsets": (check.LENGTHS[k - 1] if old else [])
                + [0] * (len(shape) - old),
                "calls": [100 * k + 2, 100 * k + 13],
                "frames": [],
            }
        )
    return {"begin": {"start": 1}, "end": {"stamp": 2400}, "doc": {"records": rows}}


def test_decode_continuity_is_proved_for_every_slot():
    base = records()
    _, frames, unique = check._receipts(base, "A", 100)
    assert not frames and len(unique) == 167
    for k, slots in check.ARRIVING.items():
        for j in range(slots):
            for field, bad in (("offsets", 0), ("inputs", "0" * 64)):
                trial = deepcopy(base)
                trial["doc"]["records"][k][field][j] = bad
                with pytest.raises(ValueError):
                    check._receipts(trial, "A", 100)


def test_refuse_hidden_reuse_unscheduled_retries_and_changed_stress():
    for k, field in [(1, "inputs"), (20, "calls"), (22, "inputs"), (12, "frames")]:
        trial = records()
        row = trial["doc"]["records"][k]
        if field == "inputs":
            row[field][-1] = trial["doc"]["records"][0]["inputs"][0]
        elif field == "calls":
            row[field] = [1902, 1913]
        else:
            row[field] = [{}]
        with pytest.raises(ValueError):
            check._receipts(trial, "AA", 100)


def test_require_physical_boundaries_even_if_all_tokens_remain():
    layer = dict.fromkeys(("routes", "values", "gate", "up"), "a" * 64)

    def frame(n):
        return {"columns": n, "layers": [layer] * 3}

    assert len(list(check._frames({"frames": [frame(52), frame(29)]}, "B", 1))) == 6
    for spans in ((81,), (29, 52), (51, 30), (52, 29, 1)):
        with pytest.raises(ValueError):
            list(check._frames({"frames": [frame(n) for n in spans]}, "B", 1))
