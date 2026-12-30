"""Interventions on header placement, forecasting and precommitted stopping."""

import pytest

from ironmule import expert_header as order
from ironmule._experience_store import encode, sha
from ironmule.expert_transfer import Label, choices
from lab.portable_gpu import dream_nibble520_search as rules
from lab.portable_gpu import dream_nibble521_cuda as design


def prior(a):
    s = 1 + int(a.program.paired)
    return Label(a, sha(a.key.encode()), (8,) * s, -1, (-4,) * s, ("lead_single",))


def success(a):
    s = 1 + int(a.program.paired)
    return Label(a, sha(("new" + a.key).encode()), (12,) * s, -1, (2,) * s, ())


def test_prediction_must_precede_the_result_and_duplicates_have_cost():
    training = tuple(prior(a) for a in choices(True, "y"))
    policy = order.Intervention(True, "y", training)
    action, first = policy.choose()
    assert first["commit"] == sha(
        encode([0, action.key, {k: v for k, v in first.items() if k != "commit"}])
    )
    first.clear()
    with pytest.raises(ValueError):
        policy.checkpoint()
    with pytest.raises(ValueError):
        policy.observe(success(choices(True, "x")[0]))
    policy.observe(prior(action))
    state = policy.checkpoint()
    assert (
        state["remaining"] == 7 and state["history"][0]["forecast"] and not policy.fit
    )
    assert policy.losses == {"cold": 0, "aligned": 0}
    for _ in range(7):
        a, before = policy.choose()
        policy.observe(success(a))
        assert before == policy.receipts[-1]["forecast"]
    assert policy.losses["aligned"] > 0 and policy.losses["cold"] > 0
    with pytest.raises(ValueError):
        policy.choose()
    with pytest.raises(ValueError):
        order.Intervention(True, "y", training[::-1])
    with pytest.raises(ValueError):
        order.check_prior("yp", training)


def test_failed_lead_has_a_separate_head_and_a_stale_arm_cannot_vote():
    menu = choices(True, "x")
    cold = order.Intervention(True, "x", ())
    trained = order.Intervention(True, "x", tuple(prior(a) for a in menu[:8]))
    assert set(trained.predict(menu[0])["heads"]) == {"cold", "aligned"}
    assert (
        trained.predict(menu[0])["heads"]["cold"] == cold.predict(menu[0])["aggregate"]
    )
    for a in menu[8:]:
        assert trained.predict(a)["heads"]["aligned"] == cold.predict(a)["aggregate"]
    outcome = order.before(menu[0], trained.known)
    assert (outcome["single"], outcome["pair"]) == (16, 12)
    with pytest.raises(ValueError):
        trained.predict(choices(False, "x")[0])


def test_lift_has_an_exact_read_only_inverse_and_refuses_an_extra_load():
    for paired in (False, True):
        for widened in (False, True):
            before, after = design.exchange(paired, widened)
            i = design.ISSUE[int(paired)]
            assert before == i + after.removesuffix(i)
            assert (
                before.count(design.READ) == after.count(design.READ) == 1
                and "wait_group" not in after
            )
            assert after.index(design.READ) < after.index(i)
            p = choices(paired, "x")[0]
            text = before.encode()
            with pytest.raises(ValueError):
                design.lift(text + design.READ.encode(), p, {"full": sha(text)})


def test_a_tie_or_one_panel_regression_cannot_admit_transfer():
    def simulate(loss, advantage):
        panels = {}
        others = {}
        for panel in rules.race.PANELS:
            score = {
                "area": 8,
                "first": 1,
                "best": {"1": 1, "4": 1, "8": 1},
                "regret": {"1": 0, "4": 0, "8": 0},
            }
            panels[panel] = {
                "panel": panel,
                "n": 32,
                "slot_ns": 1,
                "policies": {n: score for n in rules.race.POLICIES},
            }
            others[panel] = {name: score for name in rules.PANEL}
            others[panel]["order_32"] = score | {
                "area": 8 + advantage,
                "best": score["best"] | {"8": 0 if loss and panel == "xs" else 1},
            }
        return rules.judge(panels, others)

    assert not simulate(False, 0)["further_study"]
    assert not simulate(True, 1)["further_study"]
    accepted = simulate(False, 1)
    assert (
        accepted["further_study"] and not accepted["adopt"] and not accepted["device"]
    )
