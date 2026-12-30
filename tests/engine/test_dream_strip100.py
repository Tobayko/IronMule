"""Make the treatment, clocks, pairing and held-panel scores independently falsifiable."""

from copy import deepcopy
from itertools import product
from math import log

import pytest

from ironmule import prefill_feedback as feedback
from lab.portable_gpu import dream_strip100_review as r

cap, probe, plan = r.cap, r.cap.probe, r.plan


def tickets(arm, n):
    parts = []
    for base in (1, 2):
        masks = [base | (252 if (i % 2) + 1 == base else 0) for i in range(46)]
        owned = sum(mask.bit_count() for mask in masks)
        shadow = arm == "Q"
        parts.append(
            [
                46,
                owned,
                owned * {"A": 1, "C": 14, "Q": 19}[arm],
                owned * 2 * 448 * n if shadow else 0,
                0 if shadow else 99,
                0,
                masks,
            ]
        )
    return [100, parts]


@pytest.mark.parametrize("arm,n", tuple(product(("A", "C", "Q"), (26, 55, 149, 298))))
def test_native_mask_ownership_and_remainder_rows(arm, n):
    receipt = tickets(arm, n)
    assert probe.verify_cost(receipt, n, arm) == (0 if arm == "Q" else 198)
    # Move one ticket to another node. Per-thread totals
    # stay valid while the work coverage is wrong.
    for j in (0, 1):
        m = receipt[1][j][6]
        if m[0] & 4:
            m[0] ^= 4
            m[1] |= 4
    with pytest.raises(ValueError, match="overlap or gap"):
        probe.verify_cost(receipt, n, arm)
    receipt = tickets(arm, n)
    if arm == "Q":
        receipt[1][0][3] -= 448
    else:
        receipt[1][0][4] = 0
    with pytest.raises(ValueError):
        probe.verify_cost(receipt, n, arm)


def test_treatment_does_not_match_joint_55_26():
    from lab.portable_gpu.dream_prefill_worker import calls

    assert [
        len(c) for c in calls([list(range(55)), list(range(26))], "joint", False)
    ] == [52, 29]
    for n in (29, 52, 1, 2):
        with pytest.raises(ValueError):
            probe.verify_cost(tickets("A", n), n, "A")
    clean = [100, [[0] * 6 + [[]] for _ in range(2)]]
    assert probe.verify_cost(clean, 2, "A") == 0


def test_native_source_fails_before_editing_mismatched_unit(monkeypatch):
    monkeypatch.setattr(plan.native, "design", lambda _: {"widths": [112, 32]})
    with pytest.raises(ValueError, match="native source"):
        plan.native.generate(b"", {})


def train_table():
    blocks = []
    for panel, n, arms in plan.specs(True):
        d = {"A": 100, "X": 101, "C": 100, "B": 70 if n == 26 else 120}
        blocks.append(
            [
                {"spec": [panel, n, k], "rows": [[None, None, None, [d[k], None]]]}
                for k in arms
            ]
        )
    return blocks


def test_fit_predicts_crossover_and_refuses_leaking_or_reordered_panels():
    table = train_table()
    fit = cap.fit(table)
    assert fit["local"] == 1 and fit["cv"][2] == 0
    assert fit["choices"]["pooled"]["26"] == "C"
    assert fit["choices"]["dream"] == {"26": "B", "55": "C", "149": "C", "298": "C"}
    assert fit["forecasts"]["dream"]["26"]["B"] == pytest.approx(log(0.7))
    assert not any(fit[k] for k in r.p.plan.DENY)
    for wrong in (table + table[:1], table[::-1], table[:4] + table[:4]):
        with pytest.raises(ValueError):
            cap.fit(wrong)
    table[1][0]["spec"][0] = 3
    with pytest.raises(ValueError):
        cap.fit(table)


def block(b):
    return {"A": [100, 180, 99], "X": [102, 186, 101], "B": b, "C": [130, 200, 125]}


@pytest.mark.parametrize(
    "candidate,expected",
    [
        ([110, 170, 80], "target_only"),
        ([110, 170, 99], "first_call_loss"),
        ([95, 181, 88], "later_calls_erase_gain"),
        ([98, 169, 86], "within_control_spread"),
        ([97, 174, 86], "within_control_spread"),
        ([97, 173, 92], "clear_in_block"),
    ],
)
def test_distinguish_worker_time_total_time_and_control_spread(candidate, expected):
    d = block(candidate)
    assert feedback.contrast(d, "B") == expected
    d["A"], d["X"] = d["X"], d["A"]
    assert feedback.contrast(d, "B") == expected
    assert r.compare(d, "B")["clear"] == (expected == "clear_in_block")


def test_a_success_must_survive_every_panel_and_a_tie_cannot_win():
    fs = {
        m: {"55": {"B": log(0.9), "C": log(1.3)}} for m in ("pooled", "shape", "dream")
    }
    one = (1, 55, block([90, 168, 92]))
    two = (2, 55, block([90, 183, 92]))
    report = feedback.diagnose([two, one], fs)
    assert report["by_size"]["55"] == {
        "outcomes": {
            "B": ["clear_in_block", "later_calls_erase_gain"],
            "C": ["first_call_loss"] * 2,
        },
        "next": "isolate_decode_after_prefill",
    }
    assert not any(
        report[k] for k in ("better_in_every_panel", "adopt", "causal_proof")
    )
    for data in ([one], [one, one], [one, (2, 26, two[2])], [one, two, one]):
        with pytest.raises(ValueError):
            feedback.diagnose(data, fs)
    with pytest.raises(ValueError):
        feedback.diagnose([one, two], {**fs, "dream": {"55": {"B": True, "C": 0}}})


def test_uniform_budget_matches_all_possible_searches_without_test_reallocation():
    fit = cap.fit(train_table())
    held = []
    for i, (_, n, _) in enumerate(plan.specs(False)):
        d = block([90, 160 + i, 90])
        for k in d:
            d[k].append(k == "B")
        held.append(
            {"digest": d, "n": n, "contrasts": {k: r.compare(d, k) for k in "BC"}}
        )
    scores = r.score(deepcopy(held), held, fit)
    totals = []
    for picks in product("BC", repeat=8):
        totals.append(
            scores["common_ns"]
            + sum(b["digest"][k][1] for b, k in zip(held, picks, strict=True))
        )
    assert scores["queries"] == 56 and scores["ceiling_ns"] == max(totals)
    uniform = scores["methods"]["uniform"]
    assert uniform["no_loss"] == 4 and uniform["charged_ns"] == sum(totals) / 256
    assert uniform["regret"] == pytest.approx(log(130 / 90) / 2)
