"""Chronological training, evidence separation, and transfer without authority."""

from dataclasses import replace
from statistics import fmean

import pytest

from ironmule import performance_learning as pl
from ironmule._experience_store import encode, sha


def key(x):
    return sha(encode(x))


def signal(i, device=1):
    return pl.Signal(
        key("test-domain"),
        key(["scope", device]),
        key(device),
        key(("parent", device)),
        key(("pre", i)),
        key("cpp"),
        (1.0, i / 99),
        (0.05,) * pl.ORDER,
    )


def result(i, v, device=1):
    y = [v] * pl.COUNT
    if v < 0:
        y[pl.ORDER] = 0.04
    return pl.Effect(
        signal(i, device),
        key(("post", i)),
        v > 0,
        tuple(y),
        (0.007,) * pl.COUNT,
        (True,) * pl.COUNT,
        10**9 * i,
    )


def test_veto_trains_opposing_effects_across_orders_and_changes_the_forecast():
    a = pl.Learner(signal(1))
    first = a.predict(signal(1))
    assert (
        first["trained"] == 0
        and first["pass_probability"] == 0.5
        and first["deviation_scale"] is None
    )
    a.observe((result(1, -0.03),))
    v = a.predict(signal(2))
    assert (
        v["projected"][0] < 0 < v["projected"][pl.ORDER]
        and v["pass_probability"] == 0.25
    )
    assert min(v["deviation_scale"]) >= 0.007 and not v["permission"]
    a.observe((result(2, 0.05),))
    assert a.predict(signal(3))["pass_probability"] == 0.5
    with pytest.raises(ValueError):
        replace(result(1, -0.03), passed=True)
    with pytest.raises(ValueError):
        replace(result(1, -0.03), spread=(float("nan"),) * pl.COUNT)
    with pytest.raises(ValueError):
        replace(result(1, -0.03), tested=(False,) + (True,) * (pl.COUNT - 1))


def test_commitment_prevents_doubled_trials_and_partial_or_future_updates():
    model = pl.Learner(signal(1))
    model.observe((result(1, 0.02),))
    frozen = model.branch()
    preview = frozen.predict(signal(2), baselines=True)
    duplicate = replace(result(3, 0.03), trial=result(1, 0.02).trial)
    for wrong in [
        (result(2, 0.01), duplicate),
        (result(1, 0.02),),
        (result(2, 0.03), result(2, 0.03)),
        (result(2, 0.03), result(3, 0.04, 2)),
    ]:
        with pytest.raises(ValueError):
            model.observe(wrong)
        assert encode(preview) == encode(model.predict(signal(2), baselines=True))
    with pytest.raises(ValueError):
        model.predict(replace(signal(2), domain=key("other")))
    assert not model.predict(signal(2, device=2))["local_device"]
    model.observe((result(2, -0.04), result(3, 0.04)))
    assert frozen.predict(signal(2), baselines=True) == preview
    assert model.predict(signal(4))["panels"] == 2
    assert frozen.state != model.state
    with pytest.raises(ValueError):
        model.predict(signal(3))


def test_cpu_rebuild_and_calibration_score_before_an_entire_device_enters_training():
    rows = tuple(result(i, -0.06) for i in range(1, 4))
    a = pl.Learner(signal(1))
    a.observe(rows)
    assert a.regret[0][pl.EXPERTS.index("neutral")] == pytest.approx(
        fmean(map(abs, rows[0].gains))
    )
    assert (
        a.regret[0][pl.EXPERTS.index("median")]
        == a.regret[0][pl.EXPERTS.index("neutral")]
    )
    before = a.predict(signal(13, device=8))
    for k in range(2, 5):
        a.observe(tuple(result(i, -0.06, k) for i in range(3 * k - 2, 3 * k + 1)))
    after = a.predict(signal(13, device=8))
    assert after["weights"]["probe"] < before["weights"]["probe"]
    assert after["prior_mae"]["median"] < after["prior_mae"]["neutral"]
    b = pl.Learner(signal(1))
    for k in range(1, 5):
        b.observe(tuple(result(i, -0.06, k) for i in range(3 * k - 2, 3 * k + 1)))
    assert encode(after) == encode(b.predict(signal(13, device=8)))
