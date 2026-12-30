"""Small counterexamples to clock attribution. Synthetic inputs cannot qualify service."""

from copy import deepcopy
from fractions import Fraction

import pytest

from lab.portable_gpu import dream_coupled_boundary as boundary
from lab.portable_gpu import dream_coupled_clocks as clocks
from lab.portable_gpu import dream_coupled_gpu as gpu
from lab.portable_gpu import dream_coupled_learning as learning
from lab.portable_gpu import dream_coupled_transfer as transfer


def _period(candidate, control, gate=True):
    def events(timings):
        front, other, last = timings
        return [
            [n, 1, *v, True]
            for n, v in [(55, front)] * 5
            + [(31, other)] * 11
            + [(55, last), (26, last)]
        ]

    arms = [events(control), events(candidate), events(control)]
    first = [max(e[2] for e in rows) for rows in arms]
    finish = [max(e[3] for e in rows) for rows in arms]
    rate = [
        18 / (max(e[3] for e in rows[:16]) / 1000 + max(e[3] for e in rows[16:]) / 1000)
        for rows in arms
    ]
    values = dict(zip(clocks.METRICS, (first, finish, rate), strict=True))
    for k, i in (("55", 16), ("26", 17)):
        values[k + ".ttft_ms"] = [r[i][2] for r in arms]
    return {"mixed_requests": arms, "values": values, "mixed_tps_gated": gate}


def test_moving_a_first_frame_also_moves_completion_without_double_credit():
    p = _period([(90, 110), (30, 70), (20, 30)], [(80, 100), (30, 70), (20, 30)])
    result = clocks.solve(clocks.constraints(p))
    assert result["all"] == pytest.approx(1 / 9)
    assert result["first_only"] == pytest.approx(1 / 9)
    assert result["after_only"] is result["tail_only"] is None
    assert result["handles_needed"] == 1
    assert result["before"] == pytest.approx(1 / 8)


def test_second_slowest_member_becomes_the_new_wave_maximum():
    # TTFT and end p95 already meet the controls. Both maxima must add to 110.
    p = _period([(10, 100), (10, 95), (10, 30)], [(10, 100), (10, 90), (10, 10)])
    rows = clocks.constraints(p)
    assert {row[0] for row in rows} == {"rate"}
    assert clocks.cost(rows, (0, 1)) is None
    assert float(clocks.cost(rows, (4, 5))) == pytest.approx(2 / 3)
    assert float(clocks.cost(rows, clocks.ALL)) == pytest.approx(20 / 130)
    p["mixed_tps_gated"] = False
    assert clocks.constraints(p) == []


def test_controls_are_per_metric_and_neither_can_replace_the_other():
    p = _period([(60, 95), (20, 80), (10, 20)], [(50, 100), (20, 80), (10, 20)])
    alt = _period([(60, 95), (20, 80), (10, 20)], [(70, 90), (20, 80), (10, 20)])
    p["mixed_requests"][2] = alt["mixed_requests"][2]
    for k in p["values"]:
        p["values"][k][2] = alt["values"][k][2]
    assert clocks.solve(clocks.constraints(p))["active"] == ["end", "first", "rate"]
    assert clocks.solve(clocks.constraints(p, 0))["active"] == ["end", "rate"]
    assert clocks.solve(clocks.constraints(p, 2))["active"] == ["first"]
    p["mixed_requests"][1][0][4] = False
    with pytest.raises(ValueError):
        clocks.constraints(p)


def test_joint_solution_cannot_pick_a_different_intervention_in_each_order():
    first = _period([(40, 50), (20, 30), (10, 20)], [(36, 50), (20, 30), (10, 20)])
    second = _period([(20, 30), (10, 60), (10, 20)], [(20, 30), (10, 50), (10, 20)])
    orders = clocks.constraints(first) + clocks.constraints(second)
    assert clocks.cost(orders, (0, 1)) is clocks.cost(orders, (2, 3)) is None
    assert clocks.cost(orders, (0, 3)) == Fraction(1, 5)
    assert clocks.solve(orders)["handles_needed"] == 2
    assert (
        clocks.cost([("end", clocks.vector(0, Fraction(9), Fraction(10)), 1, 9)], (1,))
        == 1
    )


def test_reversing_hidden_result_cannot_rewrite_the_committed_intervention():
    train = [
        [{"orders": [{"loss": [0.02] * 15}, {"loss": [0.03] * 15}]} for _ in range(3)]
        for _ in range(8)
    ]
    model = learning.fit(train)
    altered = deepcopy(train)
    altered[-1][-1]["orders"][1]["loss"][1] = 1.0
    assert learning.plans(model, train) == learning.plans(model, altered)
    assert learning.fit(altered) != model
    with pytest.raises(ValueError, match="training split"):
        learning.fit(train + altered[:1])


def test_sweep_distinguishes_same_family_overlap_cross_family_and_idle_markers():
    result = gpu.sweep(
        20, [[1, 8, 0], [4, 2, 0], [6, 5, 1], [11, 1, 1]], ["q4_matrix", "q5_matrix"]
    )
    assert result["sum_ns"] == 16 and result["union_ns"] == 11
    assert result["cross_family_ns"] == 3 and result["multi_event_ns"] == 5
    assert result["q4_matrix_only_ns"] == 5 and result["q5_matrix_only_ns"] == 3
    assert result["uncovered_ns"] == 9


@pytest.mark.parametrize(
    "events",
    [[[5, 3, 0], [2, 1, 0]], [[1, 0, 0]], [[2, 9, 0]], [[2, 1, -1]], [[2, True, 0]]],
)
def test_bad_event_or_partial_marker_rejected(events):
    with pytest.raises(ValueError):
        gpu.sweep(10, events, ["other"])


def test_common_boundary_partitions_shared_call_once_and_clips_solo_tail():
    calls = [[0, 12, 16, 0, ["x", "y"], []], [0, 17, 30, 0, ["y"], []]]
    assert boundary.partition(calls, 10, 20) == {
        "boundary": 10,
        "shared": 4,
        "solo": 3,
        "remaining": 3,
    }
    calls[1][1] = 15
    with pytest.raises(ValueError, match="overlap"):
        boundary.partition(calls, 10, 20)


def test_transfer_rejects_changed_tokens_late_decode_and_wrong_submission():
    run = {
        "tokens": [[1, 2], [3, 4]],
        "calls": [[[1, 3], [8, 9]], [[4, 7], [8, 9]]],
        "ns": 11,
        "decode_hits": 0,
    }
    assert transfer.endpoint(run, 0, run["tokens"]) == {
        "zero": 0,
        "common": 7,
        "own_first": 3,
        "end": 9,
    }
    with pytest.raises(ValueError):
        transfer.endpoint(run, 1, run["tokens"])
    with pytest.raises(ValueError):
        transfer.endpoint(run, 0, [[1, 2], [4, 3]])
    run["calls"][0][1][1] = 10
    with pytest.raises(ValueError, match="joint decode"):
        transfer.endpoint(run, 0, run["tokens"])
