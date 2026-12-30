"""Contract checks for the CPU router ablations, their search and replay vetoes."""

import struct
from copy import deepcopy
from fractions import Fraction

import numpy as np
import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_router_review as review

a = review.audit
s = a.study
p = a.panel
d = "0" * 64
e = "1" * 64


def test_factorial_prior_is_fixed_before_the_fresh_panel():
    pred = s.estimate([0, 8, 0, 8], 8, 0)
    assert pred["scores"] == dict(
        zip(p.ARMS, ["1/100", "9/100", "9/100", "81/100"], strict=True)
    )
    assert pred["query"] == p.ARMS[3]
    assert s.estimate([7, 1, 1, 7], 8, 0)["query"] == p.ARMS[2]
    assert s.estimate([1, 7, 7, 1], 8, 0)["query"] == p.ARMS[1]
    with pytest.raises(ValueError):
        s.estimate([0, 1, 2, 9], 8, 0)
    with pytest.raises(ValueError):
        s.predict({}, {}, {}, b"bad")


@pytest.mark.parametrize("wave", p.SIZES)
@pytest.mark.parametrize("swap", [True, False])
def test_one_control_and_all_treatments_keep_every_requested_output(wave, swap):
    n, m = p.SIZES[wave]
    for i, arm in enumerate(p.ARMS):
        first, *tail = p.schedule(wave, arm, swap)
        assert first == (
            [(int(swap), 0, 0, m), (int(not swap), 1, 0, m)],
            i,
            [m - 1, 2 * m - 1],
        )
        assert tail == ([([(0, int(swap), 26, 29)], 0, [28])] if n != m else [])
    ref = list(p.schedule(wave, "serial", swap))
    assert sorted(x[0][0] for x in ref) == [
        (0, int(swap), 0, n),
        (1, int(not swap), 0, m),
    ]
    assert all(not x[1] and x[2] == [x[0][0][3] - 1] for x in ref)


def test_closed_panel_and_order():
    for probe, count in ((True, 192), (False, 84)):
        jobs = list(p.jobs(probe))
        assert len(set(jobs)) == len(jobs) == count
        assert [x[:-1] for x in jobs if x[-1] == 0] == [
            x[:-1] for x in reversed(jobs) if x[-1] == 2
        ]
    with pytest.raises(ValueError):
        list(p.schedule("equal", "chunk", False))
    with pytest.raises(ValueError):
        list(p.schedule("mixed", "only0", False))


def test_equal_length_new_shape_does_not_weaken_original_shape_check():
    t = s.worker.t.Tensor()
    v = np.ones((110, 2048), dtype="<f4")
    t.data = v.ctypes.data
    t.ne[:] = [2048, 110, 1, 1]
    t.nb[:] = [4, 8192, 901120, 901120]
    spec = s.worker.trace.output.FULL["attn_output-3"]
    assert np.array_equal(s.worker.trace.equal_view(t, "MUL_MAT", spec), v)
    with pytest.raises(ValueError):
        s.worker.trace.output.observe(t, "MUL_MAT", spec, 110)
    t.ne[1] = 109
    with pytest.raises(ValueError):
        s.worker.trace.equal_view(t, "MUL_MAT", spec)


@pytest.mark.parametrize(
    "kind", ["rank_order", "duplicate", "float", "worker", "bool", "other_slot"]
)
def test_worker_and_ordered_top_eight_must_be_proven(kind):
    fields = {
        "ids": list(range(8)),
        "workers": [2, 2],
        "ids_digest": sha(struct.pack("<8i", *range(8))),
    }
    a.check_router(fields, 2)
    if kind == "worker":
        fields["workers"][1] = 1
    elif kind == "bool":
        fields["ids"][1] = True
    elif kind == "other_slot":
        fields["workers"] = [0, 0]
    elif kind == "duplicate":
        fields["ids"][1] = 0
    elif kind == "rank_order":
        fields["ids"].reverse()
    else:
        fields["ids"][2] = 2.0
    with pytest.raises(ValueError):
        a.check_router(fields, 2)


def request():
    trace = {
        "router": {"ids": list(range(8)), "workers": [1, 1]},
        "edge": {"cache": d},
        "head": dict.fromkeys(s.worker.trace.output.HEAD, d),
        "layers": [{"stage": {"down": d}}] * 3,
        "last": {},
        "all": {},
    }
    return {"calls": [{"trace": trace, "output": [d, d]}], "decode": [[d, d], [d, d]]}


def test_dispatch_is_separate_from_values_but_rank_order_is_not():
    x = request()
    y = deepcopy(x)
    y["calls"][0]["trace"]["router"]["workers"] = [2, 2]
    assert a.path(x) == a.path(y)
    y["calls"][0]["trace"]["router"]["ids"].reverse()
    assert a.path(x) != a.path(y)
    t = a.toggle(x, y)
    assert t["ids"] and not t["output"] and t["prefix"]
    y["calls"][0]["trace"]["edge"]["cache"] = e
    assert not a.toggle(x, y)["prefix"]


def test_only_genuine_rescues_count_and_no_solution_is_not_a_tie():
    rows = [
        [True, False, False, False],
        [False] * 4,
        [False, True, False, True],
        [False, False, False, True],
    ]
    report = review.evaluate(rows, s.estimate([0, 8, 0, 8], 8, 0))
    assert report["rescue"] == [0, 1, 0, 2] and report["harm"] == [0, 1, 1, 1]
    assert report["unsolved"] == 1 and report["both_required"] == 1
    assert report["search"] == {
        "dream": 2,
        "grid": 2,
        "coordinate": 1,
        "random_hits": 3,
        "random_trials": 12,
    }
    assert Fraction(report["brier"]["half"]) == Fraction(1, 4)
    with pytest.raises(ValueError):
        review.evaluate(rows[:-1], s.estimate([0, 8, 0, 8], 8, 0))


def valid():
    row = review.evaluate(
        [[False, False, False, True]] * 4, s.estimate([0, 8, 0, 8], 8, 0)
    )
    row["full"] = [0, 0, 0, 0]
    row["toggles"] = [
        {"prefix_drift": 0, "tail_drift": 0, "shared_drift": 0, "scores": 8}
        for _ in range(2)
    ]
    return {
        "stable": True,
        "partners": [],
        "tables": {w: [deepcopy(row), deepcopy(row)] for w in p.SIZES},
    }


@pytest.mark.parametrize(
    "kind",
    [
        "prefix_drift",
        "tail_drift",
        "shared_drift",
        "partner",
        "order",
        "no_effect",
        "one_arm",
    ],
)
def test_hidden_interaction_or_missing_control_blocks_claim(kind):
    data = valid()
    decision = review.decide(data)
    assert decision["factorial_supported"] and decision["risk_test_passed"]
    assert not decision["mixed_full_endpoints"] and not decision["full_model_transfer"]
    assert not any(decision[k] for k in s.p.plan.DENY)
    assert not decision["next"]["allow_payment"] and not decision["next"]["execute"]
    for row in data["tables"]["equal"]:
        if kind == "partner":
            data["partners"] = [["equal", 0, 1, p.ARMS[3], 1]]
        elif kind == "order":
            data["stable"] = False
        elif kind == "no_effect":
            row["toggles"][1]["scores"] = 0
        elif kind == "one_arm":
            row["from_single"][1] = 0
        else:
            row["toggles"][1][kind] = 1
    assert not review.decide(data)["factorial_supported"]


def test_good_mean_cannot_override_a_lost_holdout():
    data = valid()
    for row in data["tables"]["equal"]:
        row["brier"]["dream"] = row["brier"]["constant"]
    outcome = review.decide(data)
    assert not outcome["risk_test_passed"] and outcome["factorial_supported"]
