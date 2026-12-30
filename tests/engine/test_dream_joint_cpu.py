"""Fail closed on false attribution, invisible regressions and order bias."""

from collections import Counter
from itertools import pairwise, permutations, product

import pytest

from lab.portable_gpu import dream_joint_cpu as gen
from lab.portable_gpu import dream_joint_pressure as pressure
from lab.portable_gpu import dream_joint_study as study
from lab.portable_gpu import dream_joint_verify as verify
from lab.portable_gpu import dream_joint_worker as worker


def test_native_join_cannot_consume_user_source_or_unverified_arms():
    with pytest.raises(ValueError, match="untrusted research selection"):
        gen.selection({"program": 3}, {"adopt": False}, gen.sparse.ir.ISA)
    for code in (None, b"#include <stdio.h>", bytearray()):
        with pytest.raises(ValueError, match="unknown linked program"):
            gen.generate(code, {"small": [5, 5, 5, 6]})


def test_control_square_balances_positions_and_carryover_for_every_cycle():
    assert verify.CASES == worker.CASES and verify.PARTS == worker.PARTS
    assert len(verify.CASES) == 16
    for cycle in range(3):
        slots = Counter()
        edges = Counter()
        for case in range(16):
            order = worker.sequence("timed", case, cycle)
            assert order == verify.schedule("timed", case, cycle)
            controls = order[::6]
            assert len(order) == 24 and set(controls) == set(study.CONTROLS)
            for i, a in enumerate(controls):
                assert order[i * 6 : i * 6 + 6] == [a, "both", a, "both", a, a]
                slots[i, a] += 1
            edges.update(pairwise(controls))
        assert slots == dict.fromkeys(product(range(4), study.CONTROLS), 4)
        assert edges == dict.fromkeys(permutations(study.CONTROLS, 2), 4)


def test_joint_worker_clocks_cannot_borrow_a_parent_or_other_operator_span():
    spans = [(13, 16, "dense"), (10, 13, "parent"), (17, 19, "sparse")]
    ledger = verify.exclusive(spans, 10, 20)
    assert ledger == {"parent": 3, "dense": 3, "sparse": 2, "residual": 2}
    for fault in (
        (12, 15, "dense"),
        (17, 19, "sparse"),
        (19, 22, "dense"),
        (16, 16, "sparse"),
    ):
        with pytest.raises(ValueError, match="overlapping"):
            verify.exclusive([*spans, fault], 10, 20)


def cost(wall, first, mode):
    n = 2
    measured = mode == "both"
    ns = {
        "wall": wall,
        "first": max(first),
        "first0": first[0],
        "first1": first[1],
        "finish": wall - 3,
        "finish0": wall - 4,
        "finish1": wall - 3,
        "prefill": wall - 30,
    }
    return {
        "n": n,
        "matrix_calls": 4 * int(measured),
        "sparse_calls": 4 * int(measured),
        "clocks": {
            "parent": 10,
            "dense": 10 * int(measured),
            "sparse": 8 * int(measured),
            "wrapper": 3,
            "residual": wall - 43 - 18 * int(measured),
        },
        "ns": ns,
        "outer": 5,
        "decode": 20,
        "checks": 5,
        "cpu": wall + 10,
    }


def test_faster_aggregate_never_overrides_an_early_slot_tie_against_aa():
    a = cost(140, (78, 119), "off")
    aa = cost(137, (70, 111), "off")
    b = cost(120, (70, 90), "both")
    result = study.comparison(0, 0, 0, "off", 1, [a, b, aa], {"off": 0.1})
    assert result["violations"] == ["first0"]
    assert result["saving"]["min_slot"] == 0 and result["saving"]["wall"] > 0
    assert result["component_delta_ns"] is None
    assert result["forecast_error"] == pytest.approx(1 - 120 / 137 - 0.1)
    b["clocks"]["residual"] += 1
    with pytest.raises(ValueError, match="receipt mismatch"):
        study.comparison(0, 0, 0, "off", 1, [a, b, aa], {"off": 0.1})


def test_interaction_brackets_cover_every_pairing_and_preserve_ambiguity():
    # The median is advantageous, but there exists a slower compatible match.
    off = (120, 67, 125)
    sparse = (98, 65, 104)
    dense = (106, 66, 100)
    shadow = (123, 76, 122)
    rows = {
        name: {"elapsed": {"wall": x}}
        for name, x in zip(study.CONTROLS, (off, dense, sparse, shadow), strict=True)
    }
    val = study.contrast(rows, "wall")
    all_deltas = [
        a - b - c + d
        for a, b, c, d in product(
            [t[1] for t in (off, sparse, dense, shadow)],
            dense[::2],
            sparse[::2],
            off[::2],
        )
    ]
    assert (val["lower"], val["upper"]) == (min(all_deltas), max(all_deltas))
    assert val["state"] == "unresolved" and val["center"] < 0
    rows.pop("off")
    with pytest.raises(ValueError):
        study.contrast(rows, "wall")


def test_only_work_before_a_missed_token_can_recover_it_and_ties_still_lose():
    a, aa = cost(140, (78, 119), "off"), cost(137, (70, 111), "off")
    b = cost(120, (71, 90), "both")
    record = study.comparison(0, 0, 0, "off", 0, [a, b, aa], {"off": 0.13})
    caps = {
        "by_first_ns": {
            "dense": [1, 10],
            "sparse": [3, 8],
            "parent": [0, 10],
            "residual": [10, 20],
        },
        "work_ns": {"dense": 10, "sparse": 8, "parent": 10, "residual": 20},
        "decode_ns": 16,
    }
    summary = pressure.requirement(record, caps)
    assert summary["route"] == "prefill_required"
    assert summary["needed_ppm"] == {
        "dense": None,
        "sparse": 333334,
        "parent": None,
        "residual": 100001,
        "decode": None,
        "residual_floor": 100001,
        "residual_and_decode": 100001,
    }
    assert summary["unresolved_at_zero_cost"]["dense"] == ["first0"]
    assert summary["unresolved_at_zero_cost"]["decode"] == ["first0"]
    caps["by_first_ns"]["residual"][0] = 1
    assert pressure.requirement(record, caps)["route"] == "outside_remaining_work"
    with pytest.raises(ValueError):
        pressure.requirement(record | {"violations": []}, caps)
