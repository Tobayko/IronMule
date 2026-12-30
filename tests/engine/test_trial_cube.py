"""Check extrapolation, interactions and blinded acquisition independently."""

from fractions import Fraction

import pytest

from ironmule import trial_cube as learning

DOMAIN = "8" * 64


def panel(k, interactions):
    rows = []
    for arm in range(8):
        a, b, c = (1 - 2 * ((arm >> shift) & 1) for shift in range(3))
        rows.append(
            (11 + 3 * a - b + 4 * c, 12 + (a * b if interactions else c), 7, a * b * c)
        )
    return learning.Cube(str(k) * 64, DOMAIN, tuple(rows))


def test_opposite_cell_can_reverse_when_factors_interact():
    """Mean, additive, two-factor and unidentifiable mechanisms are different."""
    joint = panel(1, True)
    plain = panel(2, False)
    assert joint.acquired() == plain.acquired()
    assert joint.slopes() == (1, -1, None, None)
    assert plain.slopes() == (1, 1, None, None)
    model = learning.fit((joint, plain))
    assert model.coefficients == (Fraction(2, 3), 0, 0, 0)
    assert model.support == (2, 2, 0, 0)
    assert learning.fit((joint,)).coefficients[1] == Fraction(-1, 2)
    cold = learning.control(DOMAIN, 4, True)
    values = cold.predict(joint.identity, DOMAIN, joint.acquired())
    errs = learning.residuals(joint, values, (2, 4, 1, 1))
    assert errs["absolute"] == (0, Fraction(1, 2), 0, 2)
    assert errs["squared"] == (0, Fraction(1, 4), 0, 4)
    assert errs["mae"] == Fraction(5, 8) and errs["mse"] == Fraction(17, 16)
    assert learning.residuals(plain, values, (1, 1, 1, 1))["absolute"] == (0, 0, 0, 2)


def test_effect_basis_reconstructs_every_cube_with_all_interactions():
    """A missing interaction or a flipped sign loses at least one original cell."""
    for hot in range(8):
        rows = tuple((int(i == hot), 10000 * i - 71, 10**9) for i in range(8))
        u = learning.Cube("a" * 64, DOMAIN, rows)
        basis = u.effects()
        assert len(basis) == 8
        for arm in range(8):
            signs = [1]
            for bit in (1, 2, 4):
                signs += [(-v if bit & arm else v) for v in signs]
            assert u.rows[arm] == tuple(
                sum(s * v for s, v in zip(signs, column, strict=True))
                for column in zip(*basis, strict=True)
            )


def test_stale_repeated_partial_or_leaked_labels_fail_closed():
    """The learner has neither a target-dependent choice API nor device authority."""
    unit = panel(1, True)
    unseen = panel(3, False)
    model = learning.fit((unit,))
    points = unseen.acquired().points
    blind = model.predict(unseen.identity, DOMAIN, learning.Fractional(points))
    changed = learning.Cube(
        "4" * 64,
        DOMAIN,
        tuple(
            r if i in (0, 3, 5, 6) else (101, 101, 101, 101)
            for i, r in enumerate(unseen.rows)
        ),
    )
    assert blind == model.predict(changed.identity, DOMAIN, changed.acquired())
    assert learning.residuals(changed, blind, (1,) * 4) != learning.residuals(
        unseen, blind, (1,) * 4
    )
    for bad in (
        lambda: learning.fit((unit, unit)),
        lambda: learning.fit((unit, learning.Cube("5" * 64, "a" * 64, unit.rows))),
        lambda: learning.Cube("6" * 64, DOMAIN, unit.rows[:7]),
        lambda: learning.Fractional(points[1:] + points[:1]),
        lambda: learning.Fractional(((False, points[0][1]),) + points[1:]),
        lambda: learning.Fractional(points[:3] + ((7, points[3][1]),)),
        lambda: model.predict(unseen.identity, "b" * 64, unseen.acquired()),
        lambda: model.predict(unit.identity, DOMAIN, unit.acquired()),
        lambda: model.predict(unseen.identity, DOMAIN, unseen),
        lambda: learning.residuals(unseen, blind, (1, True, 0, 1)),
    ):
        with pytest.raises(ValueError):
            bad()
