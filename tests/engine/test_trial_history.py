"""Rule out feedback leakage, stale recovery and accidental budget replenishment."""

from dataclasses import replace

import pytest

from ironmule._experience_store import sha
from ironmule.trial_history import Conditions, History
from ironmule.trial_policy import Trial

DEVICE = sha(b"local")
DESIGN = sha(b"precommit")


def load(i):
    return Conditions(sha(bytes([i])), sha(bytes([i, 0])), (1, 0.5), 300)


def hit(value):
    return Trial(value, value, True, 100)


def records():
    fail = Trial(0.7, -0.01, False, 110)
    return History(
        DEVICE,
        DESIGN,
        (
            (load(0), (hit(0.1), hit(0.55), fail)),
            (load(1), (hit(0.7), fail, hit(0.95))),
        ),
    )


def session(history, method="conditioned"):
    return history.open(load(2), hardware=DEVICE, design=DESIGN, mode=method)


def test_second_choice_responds_to_the_first_label_without_touching_fixed_reference():
    bank = records()
    old = bank.dump()
    cases = (
        (0.1, "conditioned", 2),
        (0.7, "conditioned", 3),
        (0.7, "portfolio", 2),
        (0.7, "load", 2),
    )
    first = []
    for value, method, expected in cases:
        search = session(bank, method)
        arm, proposal = search.choose(remaining_ns=300, attempts_left=3)
        assert arm == bank.anchor == 1
        first.append(proposal)
        search.feedback(arm, hit(value))
        second, data = search.choose(remaining_ns=200, attempts_left=2)
        assert second == expected and data["expected_gain"] > 0
        assert data["worst"] <= data["saving"] and 0 <= data["probability"] <= 1
    assert all(v == first[0] for v in first) and old == bank.dump()


def test_timeout_or_duplicate_cannot_open_another_purchase_or_reset_the_clock():
    active = session(records())
    a, _ = active.choose(remaining_ns=300, attempts_left=3)
    with pytest.raises(ValueError):
        active.choose(remaining_ns=300, attempts_left=3)
    for k, outcome in (
        (a + 1, hit(0.1)),
        (True, hit(0.1)),
        (a, Trial(0.2, 0.2, True, 301)),
    ):
        with pytest.raises(ValueError):
            active.feedback(k, outcome)
    active.feedback(a, hit(0.1))
    with pytest.raises(ValueError):
        active.feedback(a, hit(0.1))
    for ns, trials in ((201, 2), (200, 3), (200, True)):
        with pytest.raises(ValueError):
            active.choose(remaining_ns=ns, attempts_left=trials)
    b, _ = active.choose(remaining_ns=200, attempts_left=2)
    active.feedback(b, None)
    assert active.stop_reason == "timeout"
    with pytest.raises(ValueError):
        active.feedback(b, hit(0.1))
    with pytest.raises(ValueError):
        active.choose(remaining_ns=100, attempts_left=1)


def test_recovery_requires_pinned_evidence_matching_software_hardware_and_fold():
    bank = records()
    blob = bank.dump()

    def restore(data, expected, device=DEVICE, design=DESIGN):
        return History.restore(data, expected=expected, hardware=device, design=design)

    assert restore(blob, sha(blob)).dump() == blob
    other = replace(bank, hardware=sha(b"other")).dump()
    for data, expected, device, design in (
        (blob[:-1], sha(blob), DEVICE, DESIGN),
        (blob[:-1], sha(blob[:-1]), DEVICE, DESIGN),
        (blob.replace(b'"schema":1', b'"schema":2'), sha(blob), DEVICE, DESIGN),
        (blob + b"\n", sha(blob + b"\n"), DEVICE, DESIGN),
        (other, sha(other), DEVICE, DESIGN),
        (blob, sha(blob), sha(b"other"), DESIGN),
        (blob, sha(blob), DEVICE, sha(b"new-program")),
    ):
        with pytest.raises(ValueError):
            restore(data, expected, device, design)
    for c in (
        load(1),
        replace(load(3), group=load(1).group),
        replace(load(3), sample=load(0).sample),
    ):
        with pytest.raises(ValueError):
            bank.open(c, hardware=DEVICE, design=DESIGN, mode="conditioned")
    with pytest.raises(ValueError):
        replace(bank, samples=bank.samples * 2)


def test_empty_budget_and_no_increment_stop_without_an_invented_outcome():
    bank = History(
        DEVICE, DESIGN, tuple((load(i), (hit(0.5), hit(0.4))) for i in range(2))
    )
    search = session(bank)
    assert search.choose(remaining_ns=0, attempts_left=2) is None
    assert search.stop_reason == "budget"
    second = session(bank)
    a, _ = second.choose(remaining_ns=200, attempts_left=2)
    second.feedback(a, hit(0.2))
    assert second.choose(remaining_ns=100, attempts_left=1) is None
    assert second.stop_reason == "no_observed_increment"
