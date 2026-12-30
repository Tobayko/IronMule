"""Cross-cohort falsifiers. None of the synthetic timings can qualify a device."""

from types import SimpleNamespace

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import dream_cross as plan
from lab.portable_gpu import dream_cross_feedback as policy
from lab.portable_gpu import dream_cross_trial as trial
from lab.portable_gpu.dream_cross_transport import eligible


def cold(n=55, **changes):
    values = {
        "ids": [0] * n,
        "tokens": [],
        "reused": 0,
        "reason": None,
        "first_ns": 0,
        "early_token": None,
        "limit": 12,
        "hardware_probe": False,
        "passed_over": False,
        "cancelled": None,
    }
    return SimpleNamespace(**(values | changes))


def test_matching_prompt_is_insufficient_without_a_free_adjacent_stream():
    assert eligible(6, cold(), cold(), [7, 8])
    assert not eligible(2, cold(26), cold(26), [7, 8])
    assert not eligible(6, cold(), cold(26), [7])
    assert not eligible(6, cold(), None, [7])
    assert not eligible(6, cold(), cold(), [])


@pytest.mark.parametrize(
    "changes",
    [
        {"reused": 1},
        {"tokens": [1]},
        {"first_ns": 1},
        {"reason": "cancelled"},
        {"cancelled": lambda: True},
        {"hardware_probe": True},
        {"passed_over": True},
        {"early_token": 0},
        {"limit": 8},
    ],
)
def test_no_crossing_for_live_incompatible_or_withdrawn_work(changes):
    for left, right in [(cold(), cold(**changes)), (cold(**changes), cold())]:
        assert not eligible(6, left, right, [7])


def test_recovery_cannot_retry_or_learn_from_failed_runs(tmp_path):
    db = Memory(tmp_path / "history")
    with pytest.raises(ValueError, match="parent"):
        plan.history(db, restore=True)
    aborted = plan.sealed.read("epyc-cross-abort", plan.ABORT)
    assert not aborted["abort"]["use_for_training"]
    assert not aborted["abort"]["complete_receipts"]
    assert aborted["plan"]["reference"] != plan.p.identity(plan.enrollment())
    assert all(
        t.expected not in {str(31728 + 127 * n) for n in range(37)}
        for t in plan.enrollment()
    )


def test_stop_on_reference_error_before_http(monkeypatch, tmp_path):
    def no_measure(*a):
        pytest.fail("incorrect serial answers reached HTTP")

    monkeypatch.setattr(trial.transport, "measure", no_measure)
    monkeypatch.setattr(trial.trial, "reference", lambda *a: [["text"]])
    result = trial.measure(
        None,
        SimpleNamespace(_engine=None),
        None,
        {"reference": plan.p.identity(plan.enrollment())},
        tmp_path,
    )
    assert not result["waves"] and result["stopped"] == "reference"
    assert (tmp_path / "reference.json").read_bytes() == b'[["text"]]\n'
    with pytest.raises(FileExistsError):
        trial.checkpoint(tmp_path, "reference.json", [])
    assert policy.diagnose(result, {"forecast": {}})["no_timing"]


def test_disjoint_panels_reversed_within_cohort():
    fit, other = [plan.panel(k, 0) for k in ("fit", "transfer")]
    assert (
        len({t.expected for t in fit + other})
        == len({t.prompt for t in fit + other})
        == 32
    )
    assert plan.panel("fit", 1) == fit[6::-1] + fit[:6:-1]
    assert [len({t.prompt for t in plan.panel(k, 0)}) for k in ("slot", "width")] == [
        16,
        16,
    ]


def fake_panel(name="fit", times=None):
    timing = times or {"A": 100, "X": 101, "E": 95, "T": 97, "J": 104}
    return [
        {
            "load": name,
            "direction": d,
            "arm": a,
            "tokens": 80,
            "errors": [],
            "axes": dict.fromkeys(policy.AXES, v),
        }
        for a, v in timing.items()
        for d in (0, 1)
    ]


@pytest.mark.parametrize("axis", policy.AXES)
def test_one_nanosecond_loss_against_either_control_is_a_veto(axis):
    rows = fake_panel()
    assert policy.fit(rows)["scores"]["E"]["clear"]
    rows[3]["axes"][axis] = 94
    outcome = policy.fit(rows)["scores"]["E"]
    assert not outcome["clear"] and outcome["orders"][1]["losses"] == [axis]


def test_equal_throughput_is_insufficient_and_positions_do_not_leak():
    rows = fake_panel()
    rows[4]["axes"]["duration"] = 100
    assert not policy.fit(rows)["scores"]["E"]["clear"]
    before = policy.fit(fake_panel())
    assert before["choice"] == "ET"
    target = policy.performance(
        fake_panel("transfer", {"A": 100, "X": 99, "E": 98, "J": 91, "T": 102}),
        "transfer",
    )
    result = policy.search(before["scores"], target)
    assert result["dream"]["opened"] == "ET" and not result["dream"]["hit"]
    assert result["grid"]["hit"] and result["uniform_hit"] == pytest.approx(2 / 3)
    assert result["uniform_mean_regret"] == pytest.approx((98 / 91 - 1) / 3)
    assert all(len(set(option["opened"])) == 2 for option in result["uniform"])
    with pytest.raises(ValueError, match="panel cells"):
        policy.fit(fake_panel("transfer"))


def test_duplicate_or_invalid_cells_do_not_train():
    rows = fake_panel()
    for bad in [
        rows[:-1],
        rows[:-1] + [rows[0]],
        rows[:-1] + [{**rows[-1], "errors": ["text"]}],
        rows[:-1] + [{**rows[-1], "tokens": 79}],
    ]:
        with pytest.raises(ValueError, match="panel cells"):
            policy.fit(bad)


def test_interrupted_cohort_claim_survives_restart(tmp_path, monkeypatch):
    folder = tmp_path / "store"
    db = Memory(folder / "experience")
    root = db.append("ready.test", {}, {})
    monkeypatch.setattr(trial.parent, "review", lambda *_: None)
    monkeypatch.setattr(plan, "history", lambda *_: None)
    monkeypatch.setattr(plan, "design", lambda _: (root, {"trial": {"s": "x"}}))

    def fail(_):
        raise TimeoutError

    monkeypatch.setattr(trial, "fixture", fail)
    with pytest.raises(TimeoutError):
        trial.collect(None, folder)
    with pytest.raises(ValueError, match="spent"):
        trial.collect(None, folder)
    assert Memory(folder / "experience").verify()["entries"] == 2


def test_new_http_receipts_bind_occupancy_and_stage():
    from lab.portable_gpu import dream_cross_study as s

    raw = plan.sealed.read("epyc-cross-http", s.PIN)
    assert len(raw["waves"]) == 24
    routes = []
    for wave, poll in raw["waves"]:
        shape = s.grade.proof.validate(wave)
        route = shape["route"]
        routes.append(route)
        s.grade.polling(wave, poll, route)
        if not poll:
            with pytest.raises(ValueError, match="poll"):
                s.grade.polling(wave, [[1, 2, 9, False]], route)
            continue
        a, b, n, choice = poll[0]
        for tamper in (
            [],
            poll * 2,
            [[a, b, n - 1, choice]],
            [[a, b, n, not choice]],
            [[wave["calls"][2][1], b, n, choice]],
            [[a, wave["calls"][3][2], n, choice]],
        ):
            with pytest.raises(ValueError, match="poll"):
                s.grade.polling(wave, tamper, route)
    assert {r: routes.count(r) for r in set(routes)} == {
        "paired": 4,
        "separate": 4,
        "control": 8,
        "staged": 4,
        "nonadjacent": 2,
        "incompatible": 2,
    }


def test_target_read_before_freeze_or_refit_detected():
    from lab.portable_gpu import dream_cross_study as s

    record = plan.sealed.read("epyc-cross-forecast", s.FORECAST)
    raw = plan.sealed.read("epyc-cross-http", s.PIN)
    decision = {"training": record["note"]}
    s.validate_forecast(record, raw, decision)
    with pytest.raises(ValueError, match="forecast after"):
        s.validate_forecast(
            {**record, "forecast_ns": record["checkpoint_ns"][12]}, raw, decision
        )
    with pytest.raises(ValueError, match="changed fit"):
        s.validate_forecast(
            record, raw, {"training": {**record["note"], "choice": "JJ"}}
        )
    raw["waves"][0][0]["elapsed"] += 1
    with pytest.raises(ValueError, match="changed fit"):
        s.validate_forecast(record, raw, decision)


def test_posthoc_requires_a_local_parent_and_checks_earliest_output(tmp_path):
    from lab.portable_gpu import dream_cross_cost as cost
    from lab.portable_gpu import dream_cross_study as s

    db = Memory(tmp_path / "experience")
    with pytest.raises(ValueError, match="missing local"):
        cost.remember(tmp_path)
    assert db.verify()["entries"] == 0
    with pytest.raises(ValueError, match="unknown decision"):
        cost.decompose({"next": "inspect_per_request_completion_inside_pair"})
    raw = plan.sealed.read("epyc-cross-http", s.PIN)
    w = next(w for w, _ in raw["waves"] if w["arm"] == "J" and w["load"] == "fit")
    split = cost.parts(w)
    assert split["before"] + split["call"] + split["after"] == split["ttft"]
    w["clients"][split["leader"]]["first"] = w["calls"][3][2] - 1
    with pytest.raises(ValueError, match="critical path|accounting"):
        cost.parts(w)
