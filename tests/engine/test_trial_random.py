"""Budget, stopping and information controls for offline search comparisons."""

from dataclasses import replace
from itertools import permutations
from math import fsum

import pytest

from ironmule import trial_random as search
from ironmule._experience_store import encode, sha
from ironmule.trial_forecast import Forecaster, Proposal, Result
from ironmule.trial_portfolio import Portfolio, Search

SCOPE = sha(b"offline")


def sample(gains):
    return tuple(
        Result(
            Proposal(sha(encode(i)), sha(encode(i % 2)), (1, i / 10)),
            SCOPE,
            sha(encode([-i])),
            (0.0, 0.5),
            value,
            bool(value),
            10 + 7 * i * i,
        )
        for i, value in enumerate(gains)
    )


@pytest.mark.parametrize(
    "gains",
    [(0,), (0.25,), (0.2, 0.2, 0.2), (0, 0, 0, 0, 0), (0, 0.125, 0, 0.25, 0.125, 0)],
)
def test_random_exactly_matches_all_orders_including_tied_costly_misses(gains):
    menu = sample(gains)
    exact = search.uniform(menu, 83)
    curves = [
        search.measured(menu, 83, order) for order in permutations(range(len(menu)))
    ]
    for j, point in enumerate(exact):
        for k, value in point.items():
            assert value == pytest.approx(
                fsum(c[j][k] for c in curves) / len(curves), abs=1e-10, rel=1e-12
            )


def test_fixed_choice_consumes_one_observation_and_no_future_answers():
    menu = sample((0.25, 0, 0.25, 0, 0.125))
    known = Portfolio(Forecaster(SCOPE, 2, 2, 500))
    known.study(sha(b"prior"), (menu[:2],))
    offered = tuple(t.proposal for t in reversed(menu[2:4]))
    episode = Search(known, offered, mode="fixed", slots=2, allowance_ns=1000)
    ticket = episode.request()
    assert ticket.index == 1
    episode.observe(ticket.ticket, menu[2])
    assert episode.request() is None
    curve = search.measured(menu, 37, (1,))
    assert all(
        r["used"] == 1 and r["hit"] == 0 and r["elapsed"] == 37 + menu[1].elapsed_ns
        for r in curve
    )
    with pytest.raises(ValueError):
        search.uniform((menu[0], replace(menu[1], image=menu[0].image)), 0)
    with pytest.raises(ValueError):
        search.measured(menu, 0, (0, 1))
