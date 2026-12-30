"""An observer estimates uncertainty without qualifying any response."""

from dataclasses import replace
from math import fsum

import pytest

from ironmule import trial_risk as observer
from ironmule._experience_store import sha
from ironmule.trial_evidence import Pair, Panel, Response
from ironmule.trial_history import Conditions


def h(i):
    return sha(str(i).encode())


def sample(i):
    task = Conditions(h(("sample", i)), h(("width", i // 2)), (1.0, (-1) ** i), 5000)

    def row(j):
        ns = (100, 90, 120, 125, 110, 115) if j == 0 else (120, 110, 100, 100, 100, 120)
        return Response(h(j), h((i, j)), (Pair(h("control"), ns, (130,) * 6),))

    return Panel(task, (row(0), row(1)))


def target(panel):
    return observer.Target(panel.task, panel.programs, panel.controls)


def test_control_ties_and_physical_order_do_not_create_a_pass():
    training = tuple(sample(i) for i in range(6))
    holdout = tuple(sample(i) for i in (6, 7))
    plan = observer.freeze(
        training, tuple(map(target, holdout)), hardware=h("device"), design=h("program")
    )
    assert not plan["activation_allowed"]
    assert fsum(plan["weights"].values()) == pytest.approx(1.0)
    rows = observer.losses(plan, holdout)
    assert [v["observed"] for v in rows] == ["faster", "slower", "between", "tie"] * 2
    report = observer.assess(rows)
    assert report["n"] == 8 and report["groups"] == 1
    assert all(v == 2 for v in report["counts"].values())
    assert report["metrics"]["mixture"]["brier"] < report["metrics"]["pooled"]["brier"]
    with pytest.raises(ValueError):
        observer.losses(plan, holdout[::-1])
    with pytest.raises(ValueError):
        observer.position(1, True, 2)


def test_exclude_the_whole_repeat_group_and_never_request_future_labels():
    x, y, z = map(sample, (0, 1, 2))
    terms = list(observer._observations((x, y, z)))
    k = terms[0][0]
    assert observer._votes(terms, k) == observer._votes(terms[-4:], k)
    settings = {"hardware": h("machine"), "design": h("program")}
    with pytest.raises(ValueError):
        observer.freeze((x, z), (target(y),), **settings)
    with pytest.raises(ValueError):
        observer.freeze((x, y), (target(z),), **settings)
    with pytest.raises(ValueError):
        observer.freeze((x, z), (sample(5),), **settings)
    prospect = target(sample(5))
    with pytest.raises(ValueError):
        observer.freeze(
            (x, z), (replace(prospect, programs=x.programs[::-1]),), **settings
        )
    with pytest.raises(ValueError):
        observer.freeze((x, z), (prospect, prospect), **settings)
