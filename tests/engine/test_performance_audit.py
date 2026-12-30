"""Only repeated losses count. Credit tied predictions without cherry-picking."""

from dataclasses import replace

import pytest
from test_performance_learning import result, signal

from ironmule import performance_audit as audit
from ironmule import performance_learning as pl


def test_repeated_loss_must_be_negative_on_both_orders_and_gated():
    raw = result(1, -0.01)
    y = [0.0] * pl.COUNT
    mask = [True] * pl.COUNT
    y[0], y[pl.ORDER] = -0.15, 0.05
    y[1], y[1 + pl.ORDER] = -0.14, -0.04
    y[-1] = y[pl.ORDER - 1] = -0.22
    mask[-1] = mask[pl.ORDER - 1] = False
    e = replace(raw, gains=tuple(y), tested=tuple(mask))
    neutral = [0.0] * pl.COUNT
    x = audit.score(neutral, e)
    assert (
        x["abstained"] and x["actual"] == [1] and x["regret"] == 0.04 and not x["match"]
    )
    p = [-0.2 if i % pl.ORDER in (1, 8) else 0.0 for i in range(pl.COUNT)]
    s = audit.score(p, e)
    assert (
        s["predicted"] == [1, 8]
        and s["match"] == s["load_match"] == 0.5
        and s["regret"] == 0.02
    )
    assert audit.score(y, e)["regret"] == 0 and audit.score(y, e)["match"] == 1


def test_predict_then_grade_preserves_sign_and_does_not_infer_a_cause():
    a = pl.Learner(signal(1))
    axes = tuple(map(str, range(pl.COUNT)))
    e = result(1, -0.08)
    p = a.predict(e.signal)
    d = audit.diagnose(p, e, axes)
    assert d["residual"] == list(e.gains) and d["brier"] == 0.25
    assert (
        d["cause"] is None
        and d["next_check"] == "remove_one_change_match_load_and_parent"
    )
    assert d["direction"]["order_reversal"] == 1 and d["positive_axes"] == [
        str(pl.ORDER)
    ]
    q = result(2, 0.03)
    assert (
        audit.diagnose(a.predict(q.signal), q, axes)["next_check"]
        == "isolate_beneficial_change_on_holdout"
    )
    with pytest.raises(ValueError):
        audit.diagnose(p, q, axes)
    with pytest.raises(ValueError):
        audit.diagnose(dict(p, permission=True), e, axes)
