"""A prepaid prefix is part of the ceiling and may never be counted twice."""

from fractions import Fraction

import pytest

from lab.portable_gpu import lease_debits as d


def bracket():
    record = {
        "started": 100,
        "verified": 705,
        "idle": 710,
        "version": 64,
        "covered": 3600,
        "rate": "0.69",
        "hour": [{"billed_ms": 600000, "total": "0.12"}],
    }
    points = [
        [d.ledger.utc(t), str(v), ms, str(w)]
        for t, v, ms, w in [
            (720, "9.928", 0, "0"),
            (1040, "9.88", 0, "0"),
            (1200, "9.88", 360000, "0.072"),
            (1300, "9.88", 600000, "0.12"),
            (90000, "9.88", 600000, "0.12"),
        ]
    ]
    return record, points, Fraction(10), Fraction("9.88"), 90100, 75


def test_partial_is_credited_once_inside_the_gross_limit_without_credit_for_tail():
    result = d.partial(*bracket())
    assert result["confirmed_prefix_cents"] == 7
    assert result["remaining_protection_cents"] == 68
    assert result["repeat_charge_stress_cents"] == 38
    assert result["gross_cents"] == 75 and "launch_authorized" not in result


def test_full_posting_and_debit_alone_do_not_prove_a_partial():
    args = bracket()
    del args[1][2]
    with pytest.raises(ValueError):
        d.partial(*args)


def test_cent_boundary_is_rounded_down_even_inside_tolerance():
    args = bracket()
    args[1][0][1] = "9.9300000001"
    args[1][2][2:] = [350000, "0.07"]
    assert d.partial(*args)["confirmed_prefix_cents"] == 6


def test_changed_time_amount_or_order_rejects_an_apparently_balanced_account():
    for index, key, value in (
        (0, 1, "9.9280001"),
        (2, 2, 310000),
        (2, 2, True),
        (2, 3, "0.073"),
        (3, 1, "9.881"),
        (3, 0, d.ledger.utc(1200)),
        (4, 0, d.ledger.utc(4200)),
        (4, 3, "0.14"),
    ):
        args = bracket()
        args[1][index][key] = value
        with pytest.raises(ValueError):
            d.partial(*args)


def test_no_reconciliation_if_retained_cash_cannot_absorb_full_independent_charge():
    args = bracket()
    args[0]["idle"] = 2950
    with pytest.raises(ValueError, match="independent protection"):
        d.partial(*args)
