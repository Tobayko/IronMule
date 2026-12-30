"""Check exact time-limited sampling and the point at which a label is visible."""

from collections import Counter
from dataclasses import replace
from itertools import permutations

import pytest

from ironmule import trial_window as race
from ironmule._experience_store import encode, sha
from ironmule.trial_forecast import Forecaster, Proposal, Result
from ironmule.trial_portfolio import Portfolio

DOMAIN = sha(b"held-out-compiler")


def sample(winners):
    return tuple(
        Result(
            Proposal(sha(encode(i)), sha(encode(i % 2)), (1, i / 10)),
            DOMAIN,
            sha(encode([i])),
            (0.0,),
            float(i in winners),
            i in winners,
            t,
        )
        for i, t in enumerate((5, 11, 1, 7, 5, 10))
    )


def test_every_random_order_has_correct_absorbing_time_and_stopping_reason():
    for winners in (set(), {4}, {0, 3, 5}, set(range(6))):
        rows = sample(winners)
        for budget in (0, 10, 11, 15, 16, 22, 32, 66):
            limits = race.Window(4, 11, budget)
            counted = Counter()
            for order in permutations(range(len(rows))):
                used = spent = 0
                hit = False
                for i in order[:4]:
                    if spent + 11 > budget:
                        break
                    spent += rows[i].elapsed_ns
                    used += 1
                    if rows[i].passed:
                        hit = True
                        break
                counted[hit, used, spent] += 1
            assert counted == race.uniform(rows, limits)


def test_time_is_reserved_before_any_purchase_including_cheap_success():
    rows = sample({2})
    model = Portfolio(Forecaster(DOMAIN, 2, 1, 11))

    def run(budget):
        visits = []

        def inspect(ticket):
            visits.append(ticket.index)
            return rows[ticket.index]

        trace = race.play(
            model,
            tuple(r.proposal for r in rows),
            race.Window(4, 11, budget),
            "grid",
            inspect,
        )
        assert tuple(visits) == tuple(range(trace["used"]))
        assert (trace["hit"], trace["used"], trace["elapsed_ns"]) == race.evaluate(
            rows, race.Window(4, 11, budget), tuple(range(6))
        )
        return trace["reason"], visits

    assert run(10) == ("insufficient_time", [])
    assert run(15) == ("insufficient_time", [0])
    assert run(26) == ("insufficient_time", [0, 1])
    assert run(27) == ("hit", [0, 1, 2])
    assert not model.model.rows


def test_rejected_receipt_never_pays_for_another_attempt_or_updates_training():
    rows = sample({1})
    model = Portfolio(Forecaster(DOMAIN, 2, 1, 11))
    before = model.state
    for bad in (
        rows[1],
        replace(rows[0], elapsed_ns=12),
        replace(rows[0], domain=sha(b"other")),
    ):
        visits = []

        def purchase(ticket, trial=bad, calls=visits):
            calls.append(ticket.index)
            return trial

        with pytest.raises(ValueError):
            race.play(
                model,
                tuple(r.proposal for r in rows),
                race.Window(4, 11, 44),
                "grid",
                purchase,
            )
        assert visits == [0] and model.state == before and not model.model.rows
    with pytest.raises(ValueError):
        race.uniform((rows[0], rows[0]), race.Window(1, 11, 11))
    with pytest.raises(ValueError):
        race.evaluate(rows, race.Window(1, 11, 11), (0, 1, 2, 3, 4, True))
