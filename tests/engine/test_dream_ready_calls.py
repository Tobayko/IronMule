"""Small hand-written native traces, independent of engine and transport."""

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu.dream_ready_calls import validate


def _call(ns, rows, keys, picks, batch=0):
    return [batch, ns, ns + 3, sha(encode(rows)), list(keys), picks]


def _job(slot, admit, ticks, tokens, batch=0):
    return {
        "batch": batch,
        "slot": slot,
        "admit": admit,
        "first": ticks[0] - 1,
        "ticks": ticks,
        "tokens": tokens,
        "finished": ticks[-1] + 1,
    }


def _trace():
    ids = {"a": [1, 2], "b": [3, 4], "c": [5], "d": [6], "e": [7]}
    jobs = {
        "a": _job(0, 1, [15, 35, 45], [8, 9, 10]),
        "b": _job(1, 1, [17, 37], [11, 12]),
        "c": _job(2, 19, [25, 47], [13, 14]),
        "d": _job(1, 39, [49], [15]),
        "e": _job(0, 51, [65], [16], 1),
    }
    calls = [
        _call(
            10,
            [[1, 0, 0, False], [2, 1, 0, True], [3, 0, 1, False], [4, 1, 1, True]],
            "ab",
            [8, 11],
        ),
        _call(20, [[5, 0, 2, True]], "c", [13]),
        _call(30, [[8, 2, 0, True], [11, 2, 1, True]], "ab", [9, 12]),
        _call(
            40,
            [[9, 3, 0, True], [13, 1, 2, True], [6, 0, 1, True]],
            "acd",
            [10, 14, 15],
        ),
        _call(60, [[7, 0, 0, True]], "e", [16], 1),
    ]
    return calls, ids, jobs, 80


def test_join_reuse_and_new_batch_count_shared_native_time_once():
    assert validate(*_trace()) == {
        "native_ns": 15,
        "prefill_ns": 9,
        "decode_ns": 3,
        "mixed_ns": 3,
        "calls": 5,
        "shared_calls": 3,
        "prefill_pairs": 1,
        "shared_decode": 1,
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda c, i, j: i["a"].reverse(),
        lambda c, i, j: c[2][5].reverse(),
        lambda c, i, j: c[1].__setitem__(1, 16),
        lambda c, i, j: c[2].__setitem__(1, 24),
        lambda c, i, j: c[2].__setitem__(0, 1),
        lambda c, i, j: c[-1].__setitem__(0, 3),
        lambda c, i, j: c[-1].__setitem__(4, [[]]),
        lambda c, i, j: c.pop(),
        lambda c, i, j: c.append(_call(67, [], "e", [16], 1)),
        lambda c, i, j: j["d"].update(admit=36),
        lambda c, i, j: j["c"].update(admit=1),
        lambda c, i, j: j["c"].update(admit=12),
        lambda c, i, j: j["a"].update(first=12),
        lambda c, i, j: j["b"].update(first=14),
        lambda c, i, j: j["a"].update(finished=48),
        lambda c, i, j: j["c"].update(slot=True),
        lambda c, i, j: j["e"].pop("ticks"),
        lambda c, i, j: j["e"].update(admit=49),
    ],
)
def test_bad_provenance_clock_or_step_fails_closed(change):
    calls, ids, jobs, elapsed = _trace()
    change(calls, ids, jobs)
    with pytest.raises(ValueError):
        validate(calls, ids, jobs, elapsed)


def test_native_digest_alone_cannot_authorize_active_slot_alias():
    calls, ids, jobs, elapsed = _trace()
    jobs["c"]["slot"] = 0
    calls[1] = _call(20, [[5, 0, 0, True]], "c", [13])
    calls[3] = _call(
        40, [[9, 3, 0, True], [13, 1, 0, True], [6, 0, 1, True]], "acd", [10, 14, 15]
    )
    with pytest.raises(ValueError, match="slot"):
        validate(calls, ids, jobs, elapsed)
