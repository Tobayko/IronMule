"""A malformed label or a reused branch may change the next real experiment."""

import math

import pytest

from ironmule.trial_policy import Policy, Trial


def test_recursive_ridge_matches_closed_form_and_never_uses_another_branch():
    base = Policy(2)
    a, b = (1, 1), (1, -1)
    v = Trial(0.25, 0.125, True, 5)
    base.observe("other/1", a, v, 10)
    expected = base.predict(a)
    assert expected["saving"] == pytest.approx(0.25 * 2 / 3)
    assert expected["worst"] == pytest.approx(0.125 * 2 / 3)
    assert expected["expected_cost_fraction"] == pytest.approx(1 / 3)
    assert expected["probability"] == pytest.approx(2 / 3)
    assert expected["uncertainty"] ** 2 == pytest.approx(2 / 3)
    before = base.state()
    branch = base.branch()
    branch.observe("here/1", b, Trial(0.3, -0.5, False, 12), 10)
    assert base.state() == before and base.predict(b)["saving"] == 0
    assert branch.predict(b)["saving"] == pytest.approx(0.2)
    assert branch.predict(b)["worst"] == pytest.approx(-1 / 3)
    assert branch.predict(b)["probability"] == 0
    assert branch.predict(b)["score"] < branch.predict(b, explore=True)["score"]
    # Rounding of a projection after two orthogonal floating point updates.
    updated = branch.predict(a)
    for key, value in expected.items():
        assert abs(updated[key] - value) <= 2 * math.ulp(value)
    branch.state()["weights"][0][0] = 50
    assert branch.predict(a) == updated and base.predict(a) == expected


def test_duplicate_invalid_and_overflowing_feedback_is_rejected_without_state_change():
    model = Policy(2)
    result = Trial(-0.2, -0.4, False, 12)
    model.observe("initial", (1, 1), result, 10)
    before = model.state()
    for params in (
        (True, 0.1, True, 12),
        (0.25, 0.4, True, 10),
        (0.2, float("nan"), False, 12),
        (0.1, -0.1, True, 11),
        (0.25, 0.1, True, False),
        (0.2, 0.1, True, 2**64),
    ):
        with pytest.raises(ValueError):
            Trial(*params)
    for name, x, unit in (
        ("initial", (1, 1), 10),
        ("next", (1, 1), 0),
        ("next", (1, -1, 1), 10),
        ("next", (0, 0), 10),
        ("next", (1, True), 10),
        ("next", (1, float("inf")), 1),
    ):
        with pytest.raises(ValueError):
            model.observe(name, x, result, unit)
        assert before == model.state()
