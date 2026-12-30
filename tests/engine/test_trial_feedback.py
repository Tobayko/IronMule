"""Counterfactual acquisition must agree with the historical endpoints."""

from dataclasses import replace
from itertools import product

import pytest

from ironmule import trial_feedback as feedback
from ironmule._experience_store import encode, sha
from ironmule.trial_forecast import Forecaster, Proposal, Result
from ironmule.trial_portfolio import Portfolio, Search

DOMAIN = sha(b"synthetic-diagnosis")


def sample(i):
    passed = (i % 3) == 1
    proposal = Proposal(
        sha(encode(i)), sha(encode(i % 4)), (1, (i % 7) / 8, (i % 5) / 8)
    )
    return Result(
        proposal,
        DOMAIN,
        sha(encode([i])),
        (0.5 if passed else -0.75,),
        float(passed),
        passed,
        1 + i % 7,
    )


def test_decision_endpoints_and_late_outcome_cannot_modify_earlier_tickets():
    model = Portfolio(Forecaster(DOMAIN, 3, 1, 7))
    training = tuple(sample(i) for i in range(10))
    model.study(sha(b"training"), (training,))
    prior = model.state, model.losses, model.model.commitment
    labels = tuple(sample(i) for i in range(11, 19))
    menu = tuple(r.proposal for r in labels)
    for mask in range(16):
        full = feedback.episode(model, menu, mask, lambda k, _: labels[k])
        stop = full["order"][3]

        def changed(i, _, at=stop):
            return (
                replace(labels[i], elapsed_ns=1 + labels[i].elapsed_ns % 7)
                if i == at
                else labels[i]
            )

        branch = feedback.episode(model, menu, mask, changed)
        assert branch["steps"][:3] == full["steps"][:3]
        assert branch["steps"][3][0] == full["steps"][3][0]
        assert branch["steps"][3][1] != full["steps"][3][1]
        if mask in (0, 1, 14, 15):
            rule = "adaptive" if mask & 14 else "ranking"
            search = Search(model, menu, mode=rule, slots=8, allowance_ns=56)
            orders = []
            while (ticket := search.request()) is not None:
                orders.append(ticket.index)
                search.observe(ticket.ticket, labels[ticket.index])
            assert orders == full["order"]
        assert prior == (model.state, model.losses, model.model.commitment)


def test_repeated_outcome_or_wrong_source_aborts_without_pausing_another_agent():
    model = Portfolio(Forecaster(DOMAIN, 3, 1, 7))
    rows = tuple(sample(i) for i in range(4))
    menu = tuple(r.proposal for r in rows)
    for mask in (0, 15):
        for wrong in ("identity", "image", "time"):
            visited = []

            def bad(i, _, calls=visited, k=wrong):
                calls.append(i)
                if len(calls) == 1:
                    return rows[i]
                if k == "identity":
                    return rows[calls[0]]
                return (
                    replace(rows[i], image=rows[calls[0]].image)
                    if k == "image"
                    else replace(rows[i], elapsed_ns=8)
                )

            with pytest.raises(ValueError):
                feedback.episode(model, menu, mask, bad)
            assert len(visited) == 2 and not model.model.rows


def test_all_interactions_keep_their_signs_and_hold_other_factors_fixed():
    # A pure second-order interaction and an independent additive effect.
    values = tuple(3 * a * b - 2 * d for d, _, b, a in product(range(2), repeat=4))
    effects = feedback.contrasts(values)
    assert len(effects) == 15
    assert effects["history+fit"] == [3] * 4 and effects["exploration"] == [-2] * 8
    assert effects["history"] == [0, 3] * 4
    assert not any(
        sum(map(abs, v))
        for k, v in effects.items()
        if k not in ("history", "fit", "history+fit", "exploration")
    )
    with pytest.raises(ValueError):
        feedback.contrasts(values[:-1])
