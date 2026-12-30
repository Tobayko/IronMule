"""Interventions on the acquisition and restart boundary, never GPU labels."""

import json
from dataclasses import replace

import pytest

from ironmule import expert_race as race
from ironmule import expert_transfer as transfer
from ironmule._experience_store import encode, sha

SCOPE = sha(b"frozen independent environment")


def response(a, n=3):
    size = 1 + int(a.program.paired)
    return transfer.Label(
        a, sha(a.key.encode()), (n,) * size, 0, (0,) * size, () if n > 0 else ("loss",)
    )


def priors():
    return tuple(
        response(transfer.Action(p, "legacy"))
        for paired in (False, True)
        for p in race.old.menu(paired)
    )


def test_replay_validates_every_choice_and_binds_prior_and_scope():
    training = race.prefix(priors(), True, 8)
    policy = transfer.Learner(True, "x", training)
    for i in range(8):
        action = policy.choose()
        with pytest.raises(ValueError):
            policy.checkpoint()
        policy.observe(response(action, i - 3))
        body = policy.seal(SCOPE)
        resumed = transfer.Learner.restore(
            True, "x", training, body, subject=SCOPE, expected=sha(body)
        )
        assert resumed.checkpoint() == policy.checkpoint()
        policy = resumed
    with pytest.raises(ValueError):
        policy.choose()
    f = policy.checkpoint()
    f["history"][0]["forecast"].clear()
    assert policy.seal(SCOPE) == body
    for where in ("label", "forecast", "aggregate", "next_weights"):
        obj = json.loads(body)
        obj["state"]["history"][2][where].clear()
        bad = encode(obj)
        with pytest.raises(ValueError):
            transfer.Learner.restore(
                True, "x", training, bad, subject=SCOPE, expected=sha(bad)
            )
    for paired, kind, old, packet, scope in (
        (True, "x", training, body[:-1], SCOPE),
        (True, "x", training, body, sha(b"other device")),
        (True, "y", training, body, SCOPE),
        (False, "x", training, body, SCOPE),
        (True, "x", training[1:] + training[:1], body, SCOPE),
        (True, "x", (replace(training[0], pressure=-7),) + training[1:], body, SCOPE),
    ):
        with pytest.raises(ValueError):
            transfer.Learner.restore(
                paired, kind, old, packet, subject=scope, expected=sha(body)
            )


def test_alias_costs_a_purchase_but_never_learns_twice():
    policy = transfer.Learner(False, "y", race.prefix(priors(), False, 8))
    a = policy.choose()
    with pytest.raises(ValueError):
        policy.choose()
    with pytest.raises(ValueError):
        policy.observe(response(transfer.Action(a.program, "x")))
    record = response(a)
    policy.observe(record)
    before = policy.weights()
    assert before != {"cold": 1 / 3, "same": 1 / 3, "other": 1 / 3}
    second = policy.choose()
    with pytest.raises(ValueError):
        policy.observe(replace(record, action=second, pressure=-1))
    policy.observe(replace(record, action=second))
    assert policy.weights() == before
    assert policy.observed[-1]["trained"] is False
    assert policy.checkpoint()["remaining"] == 6
    assert len(policy.history["cold"]) == 1


def test_each_policy_must_commit_before_valid_aligned_responses():
    training = priors()
    with pytest.raises(ValueError):
        race.validate(training)
    for name in (*race.DREAM, *race.OTHERS, "random_0", "random_127"):
        bought = []

        def ask(p, ticket, bought=bought):
            assert p not in [q for q, d in bought]
            bought.append((p, ticket))
            return response(p, len(bought) - 2)

        steps, rows, log = race.episode(training, True, "y", name, ask)
        assert [x["ticket"] for x in steps] == [d for q, d in bought]
        assert [x.action for x in rows] == [q for q, d in bought]
        if name in race.DREAM:
            assert len(log["history"]) == 8
            for i, (entry, (p, receipt)) in enumerate(
                zip(log["history"], bought, strict=True)
            ):
                assert sha(encode([name, i, p.key, entry["forecast"]])) == receipt
                assert entry["response"] == rows[i].responses()
        before = list(bought)
        bought.clear()

        def perturb(q, ticket, ask=ask, bought=bought):
            r = ask(q, ticket)
            return r if len(bought) < 4 else response(q, -31)

        race.episode(training, True, "y", name, perturb)
        assert bought[:4] == before[:4]
        assert len(bought) == (1 if name == "fixed" else 8)
    with pytest.raises(ValueError):
        race.episode(
            training,
            True,
            "y",
            "grid",
            lambda a, ticket: response(transfer.Action(a.program, "x")),
        )


def test_no_cross_path_vote_and_no_free_lookahead():
    p = transfer.choices(True, "x")[0]
    for config in (
        {"sites": (10, 0)},
        {"lead": (-1, 15)},
        {"pressure": 1},
        {"sites": (1,)},
        {"lead": (True, 1)},
    ):
        with pytest.raises(ValueError):
            replace(response(p), **config)
    values = [
        response(a, n)
        for a, n in zip(transfer.choices(True, "x")[:4], (-3, 0, 9, 2), strict=True)
    ]
    score = race.score(values, 11, 101)
    assert (
        score["first"] == 3
        and score["reserved_to_first_ns"] == 303
        and score["reserved_ns"] == 404
    )
    assert score["curve"] == [0, 0, 9, 9, 9, 9, 9, 9] and score["area"] == 54
    assert score["regret"] == {"1": 11, "4": 2, "8": 2}
    assert race.score(values[:1], 11, 101)["reserved_to_first_ns"] is None
    with pytest.raises(ValueError):
        race.score([values[0]] * 2, 11, 101)
