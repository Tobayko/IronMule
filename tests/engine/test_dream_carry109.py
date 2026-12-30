"""Refuse guessed sources of delay and cross-check treatment assignment."""

import itertools
from types import SimpleNamespace

import pytest

from lab.portable_gpu import dream_carry109_check as verify
from lab.portable_gpu import dream_carry109_worker as worker
from lab.portable_gpu import dream_head108_phases as phases


def fixture(mask="11"):
    rows = []
    for i, w in enumerate(verify.WIDTHS):
        mode = 2 if (i < 6 and mask[0] == "1") or (i == 6 and mask[1] == "1") else 1
        receipt = [mode, 25, w * 248320, 0, 0, 0] if 2 <= w <= 7 else []
        rows.append([i < 12, w, 100, receipt])
    return {
        "arm": "B",
        "case": verify.CASES[0],
        "mask": mask,
        "calls": rows,
        "wave_ns": 2500,
        "release_ns": 510,
        "pair": {"ordinal": 6, "workers": [], "ns": 100, "process_ns": 198},
        "requests": [[400, 2440] for _ in range(7)] + [[217, 1950] for _ in range(9)],
    }


def test_clock_partition_never_adds_parallel_workers_or_shared_jobs():
    row = fixture()
    row["calls"][12][3][0] = 2
    panel = phases.split(row)
    assert panel["process_pair_separate"] == 198
    assert [j["job"] for j in panel["jobs"]] == [13, 15]
    for j in panel["jobs"]:
        b = j["bins"]
        assert sum(b.values()) == 2500 and b["early_gap"] == 10
        assert (b["queue_head"], b["queue_rest"]) == (25, 75)
        assert j["floor_first"] == 167 and b["first_gap"] == 17
        assert b["tail"] == 40 and b["last_gap"] == 33


@pytest.mark.parametrize("request_stamp", [[199, 1950], [217, 1916]])
def test_clock_partition_rejects_negative_residual(request_stamp):
    row = fixture()
    row["requests"][15] = request_stamp
    with pytest.raises(ValueError):
        verify.validate_calls(row)
    row["calls"][12][3][0] = 2
    with pytest.raises(ValueError):
        phases.split(row)


def test_require_one_unambiguous_delayed_pattern_with_prior_work():
    case = {
        "case": verify.CASES[0],
        "head_alone_insufficient": True,
        "prior_exposure": True,
        "untouched_slower": False,
    }
    assert phases.design([case])["require_fresh_inputs"]
    for ambiguous in (
        [],
        [case, case],
        [{**case, "prior_exposure": False}],
        [{**case, "head_alone_insufficient": False}],
    ):
        assert phases.design(ambiguous) is None


@pytest.mark.parametrize(
    "mask,modes",
    [("10", [2, 2, 2, 4, 4]), ("01", [4, 4, 4, 2, 4]), ("11", [2, 2, 2, 2, 4])],
)
def test_native_routing_reverts_after_pair_and_checker_catches_missed_calls(
    mask, modes
):
    lib = SimpleNamespace(im107_open=lambda mode, n: mode, im107_close=None)
    policy = worker.Policy(lib, mask)
    assert [policy.im107_open(2, w) for w in (2, 2, 2, 2, 7)] == modes
    with pytest.raises(ValueError):
        policy.im107_open(2, 7)
    row = fixture(mask)
    verify.validate_calls(row)
    for i in (0, 1, 5, 6, 12):
        receipt = row["calls"][i][3]
        receipt[0] = 3 - receipt[0]
        with pytest.raises(ValueError):
            verify.validate_calls(row)
        receipt[0] = 3 - receipt[0]


def test_assignment_schedule_matches_predeclared_crossover():
    for stage in ("stock", "checked", "exact", "timed"):
        for i, case in enumerate(worker.CASES):
            assert worker.schedule(stage, case) == verify.schedule(stage, i)
    assert [m for m, a in verify.schedule("timed", 1) if a == "B"] == [
        "11",
        "01",
        "10",
        "10",
        "01",
        "11",
    ]


def test_interaction_spans_all_eight_control_combinations_even_on_opposite_signs():
    controls = [[2, -8], [-1, -3], [0, -4]]
    block = [
        {"mask": m, "delta": {"x": v}}
        for m, v in zip(("10", "01", "11"), controls, strict=True)
    ]
    estimates = [z - x - y for x, y, z in itertools.product(*controls)]
    result = verify.bounds(block, "x")
    assert result["interaction"] == [min(estimates), max(estimates)] == [-5, 11]
    block[0]["mask"] = "01"
    with pytest.raises(ValueError):
        verify.bounds(block, "x")


def test_expert_ceilings_never_add_simultaneous_workers_or_before_release_costs():
    from lab.portable_gpu import dream_carry109_memory as memory

    # Both workers in each operation overlap for its full wall interval.
    family = {
        "MUL_MAT_ID/" + kind: [1, t, t, 0, 0, t, t, t, t]
        for kind, t in [("q4_K", 20), ("q5_K", 10)]
    }
    calls = [[110, i < 12, [14, 15], 100, family] for i in range(24)]
    row = {**fixture(), "calls": calls}
    result = memory.exposure(row)
    assert result["pair_share"] == 0.30
    assert result["target_ttft_shares"] == [60 / 217] * 2
    assert result["prefill_ns"] == 360 and result["decode_ns"] == 360
    assert result["all_wave_share"] == 720 / 2500
    calls[6][3] = 29
    with pytest.raises(ValueError):
        memory.exposure(row)


def test_negative_control_problem_takes_priority_over_apparent_interaction():
    # Synthetic control ranges, unrelated to a model timing.
    keys = (
        "pair_rest",
        "head",
        "prior",
        "prior_head",
        "queue",
        "pair",
        "first_13",
        "first_15",
        "wave",
        "untouched",
    )
    rows = []
    for _ in range(4):
        for mask in ("01", "10", "11"):
            delta = {k: [-3, 4] for k in keys}
            if mask == "01":
                delta["prior"] = [1, 3]
            if mask == "11":
                delta["pair_rest"] = [10, 20]
            rows.append(
                {
                    "mask": mask,
                    "delta": delta,
                    "losses": ["pair"],
                    "pair_faster": False,
                    "wave_faster": True,
                }
            )
    study = verify.inspect(rows)
    assert study["factors"]["pair_rest"]["directions"]["interaction"] == "slower"
    assert study["next"] == "audit_pre_intervention_time_trend"
    assert not study["cause_confirmed"] and not study["clock_pass_masks"]
    rows[0]["delta"]["prior"] = [0, 3]
    assert verify.inspect(rows)["next"] == "instrument_context_before_target"
    rows[-1]["delta"]["pair_rest"] = [-4, 9]
    assert verify.inspect(rows)["next"] == "isolate_expert_matrix_cost"
