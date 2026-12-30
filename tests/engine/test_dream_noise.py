"""Mechanism tests for the unchanged CPU trial and the distinct HTTP comparisons."""

from collections import Counter
from copy import deepcopy
from itertools import pairwise

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import dream_noise_collect as collector
from lab.portable_gpu import dream_noise_study as study

http = study.http
margin = http.margin
bounds = http.veto.bounds
plan = study.plan


@pytest.fixture(scope="module")
def records():
    return http.history()


@pytest.fixture(scope="module")
def summary(records):
    return http.analyze(records)


def test_stock_trial_budget_and_balance():
    raw = http.read("epyc-noise", study.grade.PIN)
    assert raw["native"]["backend/CPU"] == plan.trace.build.LIBS["ggml-cpu"]
    assert [(r["seed"], r["lead"], r["order"]) for r in raw["rows"]] == list(
        plan.schedule()
    )
    assert len({q.prompt for s in plan.SEEDS for q in plan.tasks(s)}) == 24
    assert not {q.prompt for s in plan.SEEDS for q in plan.tasks(s)} & {
        q.prompt for s in plan.trial.SEEDS for q in plan.trial.tasks(s)
    }
    for lead in (0, 1):
        orders = [o for _, i, o in plan.schedule() if i == lead]
        for j in range(4):
            assert Counter(o[j] for o in orders) == dict.fromkeys(plan.ARMS, 3)
        adjacency = Counter(k for o in orders for k in pairwise(o))
        assert len(adjacency) == 12 and set(adjacency.values()) == {3}
    for r in raw["rows"]:
        assert len({repr(x["tokens"]) for x in r["runs"]}) == 1
        for arm in r["runs"]:
            assert (
                arm["hits"] == [0, 0]
                and arm["decode_hits"] == 0
                and arm["ns"] <= plan.trial.LIMIT_NS
            )
            if arm["arm"] == "D":
                assert arm["meter"] is None
            else:
                start, end = arm["calls"][r["lead"]][0]
                study.grade._sample(arm["meter"], end - start)


@pytest.mark.parametrize(
    "field,value",
    [("duration_ns", 2000), ("ru_nivcsw", False), ("process_ns", 0), ("ru_majflt", -1)],
)
def test_bad_counters_never_imply_zero_pressure(field, value):
    meter = {
        "duration_ns": 900,
        "process_ns": 1400,
        "ru_majflt": 0,
        "ru_minflt": 1,
        "ru_nivcsw": 1,
        "ru_nvcsw": 0,
    }
    study.grade._sample(meter, 1000)
    with pytest.raises(ValueError):
        study.grade._sample({**meter, field: value}, 1000)


def test_repeated_claim_and_changed_journal_blocked(tmp_path, monkeypatch):
    folder = tmp_path / "db"
    db = Memory(folder)
    key = db.append("prior", {}, {})
    monkeypatch.setattr(plan, "parent", lambda db: (key, {"sweep": 1}))

    def abort(_):
        assert plan.record(db, "claim")
        raise TimeoutError

    with pytest.raises(TimeoutError):
        collector.execute(db, abort)
    with pytest.raises(ValueError, match="spent"):
        collector.execute(Memory(folder), abort)
    claim = plan.record(db, "claim")["id"]
    row = study.save(db, "result", {}, {"loss": 1}, [claim], {"cpu.json": b"original"})
    assert row == study.save(
        Memory(folder), "result", {}, {"loss": 1}, [claim], {"cpu.json": b"original"}
    )
    with pytest.raises(ValueError, match="changed"):
        study.save(db, "result", {}, {"loss": 1}, [claim], {"cpu.json": b"modified"})
    with pytest.raises(ValueError, match="changed"):
        study.save(db, "result", {}, {"loss": 1}, [key], {"cpu.json": b"original"})
    assert db.verify()["entries"] == 3


def test_transfer_and_one_card_veto_preserved(summary):
    report = summary["g1"]
    assert report["forecast"]["devices"] == 17
    assert all(v["extreme"] == -1 for v in report["vetoes"][0].values())
    assert report["scores"]["mae"]["pooled"] < report["scores"]["mae"]["by_event"]
    assert len(report["omitting_one_card"]) == 17 and not report["update"]
    result = summary["g2_controls"]
    assert (
        len(result["folds"]) == 16 and sum(f["studies"] for f in result["folds"]) == 18
    )
    assert result["use_for_diagnosis_only"] and not result["change_gates"]
    assert result["training_mae"]["by_event"] == pytest.approx(0.007417989521702743)
    assert all(r["mae"]["by_event"] < r["mae"]["pooled"] for r in result["external"])
    assert (
        not summary["targets"]["stable"]
        and not summary["targets"]["transferable_diagnosis"]
    )
    assert not any(summary[k] for k in plan.DENY)


def test_control_forecast_is_blind_to_candidate_clocks_and_result(records):
    s = deepcopy(records["main"][0])
    before = margin.child_view(s)
    for t in s["attempts"]:
        t["status"] = "concealed"
        for r in t["rounds"]:
            for values in r["values"].values():
                values[1] = None
            del r["mixed_requests"]
    assert before == margin.child_view(s)
    with pytest.raises(ValueError, match="overlap"):
        margin.fit([before], {s["device"]})
    parents = http.archive.origin.load()
    p = deepcopy(parents[-1])
    expected = margin.parent_view(p)
    for r in p["rounds"]:
        for v in r["performance"]["2"].values():
            v["candidate"] = -1
        del r["mixed"]["B"]
    assert margin.parent_view(p) == expected


def test_card_votes_and_no_external_target_leak(records):
    main, other = records["main"], deepcopy(records["separate"])
    v = margin.transfer(main, other)
    for r in other[0]["attempts"][0]["rounds"]:
        r["values"]["2.ttft_p95_ms"][0] *= 2
    new = margin.transfer(main, other)
    assert (
        new["folds"] == v["folds"]
        and new["frozen"] == v["frozen"]
        and new["external"] != v["external"]
    )
    other[0]["device"] = main[0]["device"]
    with pytest.raises(ValueError, match="overlap"):
        margin.transfer(main, other)


@pytest.mark.parametrize(
    "case",
    [
        "repeated",
        "parent",
        "device",
        "order",
        "arm",
        "clock",
        "answer",
        "wave",
        "negative",
        "approval",
        "missing",
    ],
)
def test_changed_gpu_receipt_rejected(records, case):
    data = deepcopy(records)
    s = data["main"][1]
    a = s["attempts"][0]
    p = a["rounds"][0]
    if case == "repeated":
        a["trial"] = data["main"][0]["attempts"][0]["trial"]
    if case == "parent":
        s["parent"] = data["main"][0]["parent"]
    if case == "device":
        data["separate"][0]["device"] = s["device"]
    if case == "order":
        a["rounds"].reverse()
    if case == "arm":
        p["mixed_requests"].reverse()
    if case == "clock":
        p["values"]["mixed.ttft_p95_ms"][1] += 1
    if case == "answer":
        p["mixed_requests"][1][0][-1] = False
    if case == "wave":
        p["mixed_requests"][1][-1][0] = 55
    if case == "negative":
        p["mixed_requests"][1][5][2] = -1
    if case == "approval":
        a["status"] = "passed"
    if case == "missing":
        p["values"].pop("4.output_tps")
    with pytest.raises(ValueError):
        http.validate(data, http.inputs(), http.archive.origin.load())


def test_time_direction_and_single_control_loss_do_not_become_a_pass():
    assert http.veto.compare("2.output_tps", [10, 11, 12]) == {
        "loss": True,
        "extreme": 0,
    }
    assert http.veto.compare("2.ttft_p95_ms", [10, 11, 12]) == {
        "loss": True,
        "extreme": 0,
    }
    assert http.veto.compare("2.output_tps", [10, 9, 12])["extreme"] == -1
    assert http.veto.compare("2.ttft_p95_ms", [10, 9, 12])["extreme"] == 1
    assert http.veto.compare("2.ttft_p95_ms", [9, 9, 12]) == {
        "loss": False,
        "extreme": 0,
    }


def test_mixed_wave_bound_and_independent_copy_losses(summary):
    x = summary["primary"]
    assert (
        x["attempts"] == 52
        and x["periods"] == 104
        and x["responses_rechecked"] == 52 * 636
    )
    assert x["mixed"]["blocked_any"] == 49 and x["mixed"]["blocked_both"] == 29
    assert (
        x["copy_blocks_mixed_only"] == 50
        and x["pair_only_insufficient_including_copy"] == 52
    )
    assert x["mixed"]["ttft"]["blocked_against_both"] == 28
    assert x["mixed"]["tps_not_in_historical_gate"] == 2
    assert x["mixed"]["tps_blocked"] == 0
    assert summary["older_external"]["mixed"]["blocked_any"] == 4
    d = summary["wave_diagnosis"]
    assert d["primary"]["finish"] == {"55": 63} and d["external"]["finish"] == {"55": 7}
    assert d["primary"]["late_requests"] == 314
    assert d["primary"]["late_by_width"]["55"] == 289
    assert d["primary"]["still_late_if_first_matched"] == 61
    assert d["primary"]["still_late_if_remainder_matched"] == 61
    assert (
        d["replicated_association"] and d["next_diagnostic"]["highlight_tokens"] == 55
    )
    assert (
        not d["prompt_length_is_cause"]
        and not d["next_diagnostic"]["read_future_outputs"]
    )


def test_last_wave_peak_does_not_imply_first_wave_block(records):
    # Synthetic boundary check only. Earlier requests fit but the final two lose.
    p = deepcopy(records["main"][0]["attempts"][0]["rounds"][0])
    events = p["mixed_requests"][1]
    p["mixed_tps_gated"] = False
    for i, r in enumerate(events):
        r[2] = 1 if i < 16 else 3000
        r[3] = 2 if i < 16 else 4000
    p["values"]["mixed.ttft_p95_ms"][1] = 3000
    p["values"]["mixed.latency_p95_ms"][1] = 4000
    p["values"]["mixed.output_tps"][1] = sum(r[1] for r in events) / 4.002
    for k in ("55", "26"):
        p["values"][k + ".ttft_ms"][1] = 3000
    b = bounds.bound(p)
    assert (
        b["ttft"]["lost"] and b["latency"]["lost"] and not b["pair_only_insufficient"]
    )
    assert not b["ttft"]["first_sets_max"] and b["ttft"]["earlier_violations"] == 0


def test_cannot_join_authorization_to_an_observation(summary):
    result = study.combine(
        {"more_research_only": {}, "repeat": False, **plan.DENY}, summary
    )
    assert result["require_fresh_qualification"] and not result["repeat_allowed"]
    with pytest.raises(ValueError, match="forbidden"):
        study.combine(
            {"more_research_only": {}, "repeat": False, **plan.DENY, "adopt": True},
            summary,
        )
