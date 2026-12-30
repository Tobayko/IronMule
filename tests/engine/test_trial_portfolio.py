"""Faults that would let held-out labels affect advisory experiment selection."""

import itertools
from dataclasses import replace

import numpy as np
import pytest

from ironmule._experience_store import encode, sha
from ironmule.trial_forecast import MODELS, Forecaster, Proposal, Result
from ironmule.trial_portfolio import Portfolio, Search, weights

DOMAIN = sha(b"compiler-only")


def example(i):
    passed = i % 3 == 1
    x = (1, (i % 7 - 3) / 3, float(i % 2), (i % 9) / 8)
    arm = Proposal(sha(encode(i)), sha(encode(i % 4)), x)
    margins = (1.0, 0.0) if passed else (-0.2, (i % 20 - 10) / 10)
    return Result(
        arm,
        DOMAIN,
        sha(encode([i])),
        margins,
        0.375 if passed else 0.0,
        passed,
        40 + i % 57,
    )


def blank():
    return Portfolio(Forecaster(DOMAIN, 4, 2, 100))


def search(history, start=0, mode="adaptive", slots=8, clock=800):
    menu = tuple(example(i).proposal for i in range(start, start + 8))
    return Search(history, menu, mode=mode, slots=slots, allowance_ns=clock)


def test_joint_ridge_matches_batch_solve_after_adverse_observations_and_branch():
    history = blank()
    data = tuple(example(i) for i in range(120))
    log = history.study(sha(b"first"), (data[:60], data[60:]))
    assert log["size"] == 120 and log["before"] == dict.fromkeys(MODELS, 0.25)
    trained = history.model
    other = trained.branch()
    x = np.array([r.proposal.features for r in data])
    y = np.array([r.targets(100) for r in data])
    inverse = np.linalg.inv(x.T @ x + np.eye(x.shape[1]))
    np.testing.assert_allclose(trained.p, inverse, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(
        trained.w, ((inverse @ x.T) @ (y - trained.center)).T, rtol=1e-12, atol=1e-13
    )
    nxt = example(129)
    other.observe(nxt)
    assert trained.commitment != other.commitment and len(trained.rows) == 120
    assert nxt.image not in trained.images
    # A previous image or a repeated source must never count twice.
    for bad in (
        replace(nxt, image=data[1].image),
        replace(nxt, proposal=data[4].proposal),
        replace(nxt, domain=sha(b"other")),
        replace(nxt, elapsed_ns=101),
    ):
        with pytest.raises(ValueError):
            trained.observe(bad)
        assert len(trained.rows) == 120 and log["result"] == trained.commitment


def test_whole_study_scored_before_fit_and_invalid_block_never_partly_committed():
    first, second, failed = blank(), blank(), blank()
    a = tuple(example(i) for i in range(8))
    b = tuple(example(i) for i in range(8, 16))
    # Reordering validation panels may affect the fit's receipt. It cannot
    # change the forecast losses used for the meta update.
    for p in (first, second, failed):
        p.study(sha(b"past"), (tuple(example(i) for i in range(30, 46)),))
    old = failed.state
    for invalid in (
        (a, b, (a[0],)),
        (b, (replace(a[1], image=b[0].image),)),
        (a, ()),
        (b, (replace(a[0], elapsed_ns=127),)),
    ):
        with pytest.raises(ValueError):
            failed.study(sha(b"new"), invalid)
        assert failed.state == old and len(failed.model.rows) == 16
    f = first.study(sha(b"new"), (a, b))
    g = second.study(sha(b"new"), (b, a))
    assert f["losses"] == g["losses"] and f["after"] == g["after"] != f["before"]
    assert weights(first.losses) == f["after"]
    with pytest.raises(ValueError):
        first.study(sha(b"new"), (tuple(example(i) for i in range(50, 58)),))


def test_unseen_responses_and_feedback_are_isolated_between_episodes():
    history = blank()
    past = tuple(example(i) for i in range(10, 26))
    history.study(sha(b"past"), (past,))
    initial = history.model.commitment
    left = search(history)
    right = search(history)
    first = left.request()
    assert first == right.request() and first == search(history).request()
    row = example(first.index)
    different = replace(row, utility=0.0, passed=False, margins=(-1.0, -0.5))
    with pytest.raises(ValueError):
        left.request()
    a = left.observe(first.ticket, row)
    b = right.observe(first.ticket, different)
    assert a != b and left.chain != right.chain and left.request() != right.request()
    assert initial == history.model.commitment and search(history).request() == first
    with pytest.raises(ValueError):
        left.observe(first.ticket, row)
    assert left.paused and left.request() is None


def test_cannot_buy_past_the_ceiling_or_after_an_incomplete_worker():
    history = blank()
    for mode, clock in itertools.product(Search.STRATEGIES, (0, 99, 100, 219, 800)):
        episode = search(history, mode=mode, slots=5, clock=clock)
        ids = set()
        while (q := episode.request()) is not None:
            assert q.index not in ids and q.reserved_ns == 100
            ids.add(q.index)
            episode.observe(q.ticket, example(q.index))
        assert len(ids) == min(1 if mode == "fixed" else 5, clock // 100)
        assert episode.paused
    for fault in ("over", "wrong", "other", "alias", "size"):
        e = search(history)
        q = e.request()
        a = example(q.index)
        e.observe(q.ticket, a)
        p = e.request()
        b = example(p.index)
        bad = {
            "over": replace(b, elapsed_ns=101),
            "wrong": a,
            "other": replace(b, domain=sha(b"foreign")),
            "alias": replace(b, image=a.image),
            "size": replace(b, margins=(0.2,)),
        }[fault]
        with pytest.raises(ValueError):
            e.observe(p.ticket, bad)
        assert e.paused and e.request() is None and len(e.entries) == 1
    for bad in (float("nan"), True, 1.1):
        with pytest.raises(ValueError):
            replace(example(1), margins=(bad,))
    with pytest.raises(ValueError):
        replace(example(1), margins=(-1e-12, 0))
    with pytest.raises(ValueError):
        replace(example(0), utility=0.1)
