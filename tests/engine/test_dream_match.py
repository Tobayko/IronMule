"""Refuse incomplete interventions, predictive leakage and retrospective promotion."""

from copy import deepcopy
from itertools import permutations

import pytest

from lab.portable_gpu import dream_match_lesson as lesson
from lab.portable_gpu import dream_match_review as review

study, plan, transfer, gpu = lesson.study, review.plan, lesson.transfer, lesson.gpu


@pytest.fixture(scope="module")
def enrolled():
    return study.read(), study.design()


def test_both_interventions_keep_reference_but_fail_strict_gate(enrolled):
    data, fixed = enrolled
    r = study.assess(data, fixed)
    e = r["evidence"]
    assert (e["waves"], e["answers"], e["tokens_with_eos"], e["native_calls"]) == (
        42,
        84,
        4536,
        2334,
    )
    for k in ("split", "invert"):
        panel = [v for v in r["panels"] if v["type"] == k]
        assert {v["order"] for v in panel} == {"".join(p) for p in permutations("ABX")}
        assert all(v["forecast"]["source_seed"] != v["seed"] for v in panel)
    a = r["decision"]["families"]
    assert a["split"]["both"] == 3 and a["invert"]["neither"] == 8
    short, long = a["invert"]["slots"]
    assert short["earlier_than_both"] == long["later_than_both"] == 8
    assert a["invert"]["first_beats_zero_both_seeds"] == [True, True]
    assert set(r["decision"]["retire"]) == {"split", "invert"}
    assert not any(r["decision"][k] for k in study.p.plan.DENY)


def test_estimator_cannot_learn_from_own_seed():
    panels = plan.prior.study.replay()["panels"]
    for seed in study.p.http.SEEDS:
        hidden = [r for r in panels if r["seed"] != seed]
        for kind in ("split", "invert"):
            assert plan.estimate(panels, seed, kind) == plan.estimate(
                hidden, seed, kind
            )
        with pytest.raises(ValueError):
            plan.estimate(
                hidden, next(s for s in study.p.http.SEEDS if s != seed), "invert"
            )


@pytest.mark.parametrize(
    "damage",
    (
        "cpu",
        "slot",
        "join",
        "token",
        "digest",
        "chain",
        "late",
        "stream",
        "order",
        "short",
        "plan",
    ),
)
def test_reject_unmatched_or_incomplete(enrolled, damage):
    data, fixed = enrolled
    bad = deepcopy(data)
    w = bad["waves"][1]
    k = w["arrival"][-1]
    j = w["jobs"][k]
    if damage == "cpu":
        bad["cpu"] = {}
    elif damage == "slot":
        j["slot"] = 0
    elif damage == "join":
        j["dispatch"] = w["polls"][0][3] + 1
    elif damage == "token":
        w["route"][-1][3][0] += 1
    elif damage == "digest":
        w["calls"][0][3] = "0" * 64
    elif damage == "chain":
        w["polls"][-1][2] = 0
    elif damage == "late":
        j["terminal"] = j["worker"][-1][0] - 1
    elif damage == "stream":
        w["text"][k][0] = ""
    elif damage == "order":
        bad["waves"][1] = bad["waves"][0]
    elif damage == "short":
        bad["waves"].pop()
    else:
        bad["plan"] = "0" * 64
    with pytest.raises(ValueError):
        study.assess(bad, fixed)


def test_equal_throughput_or_one_slow_job_vetoes():
    base = {
        "tokens": 10,
        "last_ns": 100,
        "jobs": [dict.fromkeys((*review.CLOCKS, "native_end"), 25) for _ in range(2)],
        "native": {"prefill_ns": 5, "decode_ns": 2},
    }
    assert review.compare(base, base)["vetoes"] == ["throughput"]
    for field in review.CLOCKS:
        b = deepcopy(base)
        b["last_ns"] -= 1
        b["jobs"][1][field] += 1
        assert review.compare(b, base)["vetoes"] == ["1." + field]


def test_hidden_reverse_labels_never_choose_forecast_or_path():
    table, _ = lesson.previous.make_table(lesson.previous.read("shadow"))
    after = deepcopy(table)
    for rounds in after.values():
        for _, rev in rounds:
            rev.reverse()
    for capped in (True, False):
        a, b = [transfer.open_calls(t, "adaptive", capped) for t in (table, after)]
        assert a == b
        for i, panel in enumerate(a):
            for shape, d in panel.items():
                assert len(set(d["path"])) == 3 and d["opened"][0] == 0
                assert d["choice"] in d["opened"]
                if capped:
                    assert d["spent_ns"] <= 4 * table[shape][i][0][0]
    comparison = transfer.compare(table)
    assert not comparison["strict_advantage"] and not comparison["rank_change"]
    cpu = comparison["budgets"]["cpu"]
    assert [cpu[k]["totals"]["hits"] for k in ("adaptive", "grid", "local")] == [
        4,
        3,
        2,
    ]
    assert cpu["random"]["totals"]["cases"] == 12 * 120


def test_censored_runs_and_other_shapes_do_not_leak_into_current_step():
    table = {
        s: [[[10, 60, 30, 20, 11, 14, 12], [11] * 7] for _ in range(3)]
        for s in transfer.old.SHAPES
    }
    a = transfer.open_calls(table, "adaptive", True)
    table["26x2"][0][0][1] = 10000
    assert a == transfer.open_calls(table, "adaptive", True)
    assert all(
        v["spent_ns"] == 40 and v["opened"] == [0] for row in a for v in row.values()
    )
    table["26x2"][0][0][1] = 1
    b = transfer.open_calls(table, "adaptive", True)
    assert b[0]["26x1"] == a[0]["26x1"]


def test_different_launch_or_contradictory_gap_blocks_target():
    q4 = ["void mul_mat_vec_q_moe<(ggml_type)12, 2, true>(", [256, 8, 1], [32, 2, 1]]
    assert gpu.group(q4) == "q4"
    with pytest.raises(ValueError):
        gpu.group([q4[0], q4[1], [32, 1, 1]])
    with pytest.raises(ValueError):
        gpu.align([(q4, 1)] * 1757, [([q4[0], q4[1], [32, 1, 1]], 1)] * 1757)
    pairs = [
        {
            "seed": s,
            "step": t,
            "total_delta_ns": 2,
            "delta_ns": {"q4": 3, "q5": 1, "dense": -2},
        }
        for s in (44021, 44117)
        for t in (1, 2)
    ]
    r = {"source": gpu.archive.CAPTURE, "pairs": pairs}
    assert gpu.nominate(r) == "q4"
    pairs[3]["delta_ns"]["q5"] = 3
    assert gpu.nominate(r) is None


def test_reject_arbitrary_cuda_before_toolchain(tmp_path):
    with pytest.raises(ValueError):
        lesson.cuda.generate(b"other", b"header", "reuse")
    with pytest.raises(ValueError):
        lesson.cuda.sub("xx", "x", "y")
    (tmp_path / "cuda.json").write_text("{}")
    with pytest.raises(ValueError):
        lesson.verify_build(tmp_path)
