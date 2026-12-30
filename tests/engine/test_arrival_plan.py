"""Falsify the cold-plan replay at the input, schedule and transfer boundaries."""

import json
from itertools import product

import pytest

from ironmule import arrival_plan as plan
from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_offset_archive as audit


def test_a_separate_schedule_oracle_recovers_the_recorded_initial_and_delayed_layouts():
    for sizes, first in [(s, i) for s, i, _, _ in audit.CASES] + [
        (s, i)
        for n in range(2, 7)
        for s in product((7, 13, 16), repeat=n)
        for i in range(2, n + 1)
        if n - i != 1
    ]:
        order, calls = audit.ledger.audit.layout(sizes, first)
        expected = [
            (
                "prefill" if pre else "decode",
                [order[x] for x in slots],
                sum(sizes[order[x]] for x in slots) if pre else len(slots),
            )
            for pre, slots in calls
        ]
        assert list(plan.layout(sizes, first)) == expected


def profile():
    data = []
    for group, n in enumerate((2, 4, 8, 16)):
        key = sha(encode(group))
        for prefill, count, slots in ((True, n * 10, 2), (False, n, n)):
            data.append(
                [
                    sha(encode([key, prefill])),
                    key,
                    prefill,
                    count,
                    slots,
                    (10 + count) * 10**6,
                ]
            )
    return plan.export(data, sha(b"processor"), sha(b"engine"))


def test_costs_cover_two_full_cohorts_and_do_not_grant_authority():
    data = profile()
    r = plan.report(data, sha(data), "55,55+26,26", 30)
    assert r["predicted_last_first_ns"] == 152_000_000
    assert r["predicted_extra_wait_to_next_poll_ns"] == 90_000_000
    assert r["requests"][2]["before_ns"] == 90_000_000
    assert (
        r["requests"][0]["larger_term"] == "own"
        and r["requests"][2]["larger_term"] == "prior"
    )
    assert r["fixed_order_sensitivity_if_halved_ns"] == {
        "before_ns": 32_000_000,
        "own_ns": 31_000_000,
    }
    assert r["estimated_only"] and not any(
        r[k]
        for k in (
            "launch_allowed",
            "activation_allowed",
            "measurement",
            "g2",
            "hardware_transfer",
        )
    )
    assert plan.restore(data, sha(data))["engine"] == sha(b"engine")


def test_refuse_noncanonical_duplicate_truncated_foreign_or_unreachable_plans():
    data = profile()
    foreign = json.loads(data)
    foreign["hardware"] = sha(b"other device")
    stale = encode(foreign) + b"\n"
    duplicate = data.replace(b'{"engine":', b'{"engine":"other","engine":')
    for candidate in (
        data[:-1],
        stale,
        duplicate,
        data + b"\n",
        b"[]",
        b"[" * 5000 + b"]" * 5000,
    ):
        with pytest.raises(ValueError):
            plan.restore(candidate, sha(candidate))
    with pytest.raises(ValueError):
        plan.restore(data, sha(stale))
    for wave, lag in (
        ("4,4+4,4", 55),
        ("55,55", 1),
        ("26,26+55,55", None),
        ("4,4+5", 3),
        ("4,4+5,5", True),
        ("5,5+5,6+6,7", 10),
        ("55", None),
        ("5,999", None),
        ("4," * 20 + "5", None),
        ("055,55", None),
        ("4, 5", None),
        ("д,6", None),
    ):
        with pytest.raises(ValueError):
            plan.report(data, sha(data), wave, lag)
