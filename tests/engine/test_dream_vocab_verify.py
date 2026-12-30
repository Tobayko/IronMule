"""Identify swapped, fabricated or incomplete CPU projection records."""

from copy import deepcopy

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_vocab_verify as audit
from lab.portable_gpu import dream_vocab_worker as worker


def example(n=2, arms=(-1, 3, -1)):
    lanes = []
    for w in range(2):
        lane = []
        for i, k in enumerate(arms):
            start = 200 * i + 100
            tid = 500 + 200 * i
            lane.append(
                [
                    start + 5 * w,
                    start + 10,
                    tid,
                    start + 12,
                    start + 12 + int(k != 0) * 6,
                    start + 77 + 5 * w,
                    tid + 65,
                    start + 85,
                    k,
                    audit.signature(n, k),
                    n,
                    i,
                    w,
                    audit.OUT // 2 if k else 0,
                    n * audit.OUT // 2,
                    0,
                    0,
                    0,
                    0,
                    start - 12,
                    tid - 10,
                    tid + 82,
                    start + 108,
                    int(i == max(j for j, v in enumerate(arms) if v > 0)),
                ]
            )
        lanes.append(lane)
    hashes = [sha(str(i).encode()) for i in range(4)]
    return {"ledgers": lanes, "delivery": hashes[3], "hashes": hashes + [hashes[3]]}


def test_clock_intervals_are_nested_and_cpu_is_never_added_to_elapsed():
    record = example()
    _, records = audit.examine(record, {"window": [50, 1000, 1, 1000]}, 2, [-1, 3, -1])
    cost = records[1]
    assert (
        cost["elapsed"] == 82 == cost["dual_ns"] + cost["single_ns"] + cost["other_ns"]
    )
    assert cost["cpu"] == 130 and cost["acquisition_cpu_ns"] == 184
    assert cost["full_envelope_ns"] == 120
    assert cost["dual_ns"] == 59 and cost["single_ns"] == 5 and cost["other_ns"] == 18


def test_false_labels_timestamps_workers_code_checks_and_delivery_are_rejected():
    window = {"window": [50, 1000, 1, 1000]}
    for index, value in enumerate(
        [
            20,
            1,
            1,
            2,
            900,
            930,
            3,
            111,
            0,
            0,
            1,
            0,
            1,
            0,
            123,
            1,
            1,
            1,
            1,
            0,
            12,
            11,
            101,
            0,
        ]
    ):
        receipt = example()
        assert receipt["ledgers"][0][1][index] != value
        receipt["ledgers"][0][1][index] = value
        with pytest.raises(ValueError):
            audit.examine(receipt, window, 2, [-1, 3, -1])
    original = example()
    for change in (
        lambda r: r["hashes"].reverse(),
        lambda r: r.update(delivery=sha(b"wrong")),
        lambda r: r["ledgers"][1].pop(),
        lambda r: r["ledgers"].reverse(),
        lambda r: r["ledgers"][1].reverse(),
        lambda r: r["ledgers"][0][1].__setitem__(12, False),
    ):
        altered = deepcopy(original)
        change(altered)
        with pytest.raises(ValueError):
            audit.examine(altered, window, 2, [-1, 3, -1])


def test_body_tags_and_comparator_families_require_the_exact_width():
    for width in (1, 8, 11, 16):
        with pytest.raises(ValueError):
            audit.signature(width, -1)
    wide = example(8, [0, 3, 0])
    wide["ledgers"][1][1][9] = audit.signature(7, 3)
    with pytest.raises(ValueError):
        audit.examine(wide, {"window": [50, 1000, 1, 1000]}, 8, [0, 3, 0])
    with pytest.raises(ValueError):
        audit.examine(example(), {"window": [50, 1000, 1, 1000]}, 2, [-1, 4, -1])


def test_fresh_panels_balance_program_order_and_purchase_every_control():
    assert audit.SPLIT == worker.PARTS
    for start in range(0, 32, 8):
        audit.balanced(range(start, start + 8))
        for i in range(start, start + 8):
            assert worker.sizes(i) == tuple(audit.sizes(i))
            for stage in ("stock", "checked", "parent", "exact", "timed"):
                assert worker.order(stage, i) == audit.schedule(stage, i)
            timed = worker.order("timed", i)
            prior = 2 <= len(worker.sizes(i)) <= 7
            assert timed.count(0) == 32 and timed.count(-1) == 32 * int(prior)
            assert all(timed.count(a) == 2 + int(prior) * 2 for a in range(1, 9))
    with pytest.raises(ValueError):
        audit.balanced((0, 1, 2, 3, 4, 5, 6, 6))
