"""Synthetic transactions to check leakage, charging and invalid promotion."""

from copy import deepcopy

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_vocab_learn as rules

study = rules.study
audit = rules.audit
HW = sha(b"device")
DESIGN = sha(b"design")


def packet(arm, ns):
    return {
        "arm": arm,
        "elapsed": ns,
        "cpu": ns,
        "full_envelope_ns": ns + 50,
        "acquisition_cpu_ns": ns + 25,
        "dual_ns": ns,
        "single_ns": 0,
        "other_ns": 0,
        "brackets": [[1, 1, ns + 1, ns + 1, 2, 2 + ns // 2]] * 2,
    }


def panels(forward):
    return {
        i: [
            packet(
                a,
                1000
                if a <= 0
                else 900
                if a == (7 if study.task(i)[1] else 3) and i != 18
                else 920
                if forward and a == 5
                else 1100,
            )
            for a in audit.schedule("timed", i)
        ]
        for i in (range(16, 32) if forward else range(16))
    }


def test_full_reference_charge_and_every_order_can_veto():
    raw = panels(False)
    score, _ = study.screen(raw, forward=False)
    labels = study.response(score)
    assert labels[0, 0, 3].elapsed == 4 * (1050 + 950 + 1050)
    assert labels[0, 1, 7].elapsed == 2 * (1050 + 950 + 1050)
    assert score["windows"] == 1104 and score["all"]["wins"] == 46
    assert {study.case(study.task(i)) for i in range(32)} == set(range(32))
    pos = next(
        i
        for i, v in enumerate(raw[0])
        if i % 6 == 3 and v["arm"] == 3 and raw[0][i + 1]["arm"] == -1
    )
    raw[0][pos] = packet(3, 1001)
    bad, _ = study.screen(raw, forward=False)
    value = study.response(bad)[0, 0, 3]
    assert not value.success and value.reward == 0 and value.saving > 0
    assert bad["shapes"]["0"]["discovery"] is None
    raw[0][pos - 1] = packet(0, 1000)
    with pytest.raises(ValueError):
        study.screen(raw, forward=False)


def test_refuse_truncated_cost_understated_veto_and_mixed_folds():
    score, _ = study.screen(panels(False), forward=False)
    for mutation in ("minimum_median", "cost_ns", "success", "wins"):
        bad = deepcopy(score)
        row = bad["shapes"]["0"]["programs"]["1"]["cases"]["0"]
        dest = row if mutation in row else row["all"]
        dest[mutation] = True if mutation == "success" else dest[mutation] + 1
        with pytest.raises(ValueError):
            study.response(bad)
    kept = study.response(score)
    label = kept.pop((0, 0, 1))
    with pytest.raises(ValueError):
        rules.seed(kept, HW, DESIGN)
    kept.update({(8, 0, a): label for a in study.ARMS})
    with pytest.raises(ValueError):
        rules.seed(kept, HW, DESIGN)
    with pytest.raises(ValueError):
        rules.freeze(study.screen(panels(True), forward=True)[0], HW, DESIGN)


def test_first_choice_transfer_and_nominations_are_locked_before_forward_scoring():
    train, _ = study.screen(panels(False), forward=False)
    plan, state = rules.freeze(train, HW, DESIGN)
    assert plan["nominated"] == [3, 7]
    assert all(v["cases"] == 16 for v in plan["choice"]["validation"].values())
    unseen, _ = study.screen(panels(True), forward=True)
    result, traces = rules.replay(train, unseen, plan, state)
    assert result["vetoed_cases"] == [[18], []]
    assert result["separate_engine_screen"] == [None, 7]
    assert result["new_widths"] == [5, 6, 11, 13, 15]
    assert result["unseen"]["stats"]["meta"]["cases"] == 7
    assert result["without_width"]["2"]["stats"]["meta"]["cases"] == 13
    assert not result["advantage"] and not result["adopt"]
    for row in traces:
        assert len(row["methods"]["random"]) == 336
        for group in row["methods"].values():
            for path in group:
                actions = path["actions"]
                assert len(actions) == len({x["arm"] for x in actions}) <= 3
                assert (
                    sum(x["elapsed"] for x in actions) == path["spent"] <= path["cap"]
                )
    stale = deepcopy(plan)
    stale["initial"][0]["first"]["plan"]["arm"] = 6
    with pytest.raises(ValueError):
        rules.replay(train, unseen, stale, state)


def test_exhausted_trials_reveal_no_label_and_do_not_fill_the_history():
    t = study.response(study.screen(panels(False), forward=False)[0])
    bank, _ = rules.seed(t, HW, DESIGN)
    original = bank.dump()
    calls = []

    def pay(a, cash):
        calls.append((a, cash))

    load = rules.Load(8, 1)
    result = rules.buy_path("plan", load, bank, pay, HW, DESIGN, 3)
    assert calls == [(result["actions"][0]["arm"], 3 * load.unit_ns)]
    assert result["first"] is None and result["strict"] == 0
    assert result["spent"] == result["cap"] and bank.dump() == original
    assert result["stop_reason"] == "timeout"
