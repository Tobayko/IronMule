"""Block contamination, held-device selection bias and post-hoc scoring."""

from copy import deepcopy
from dataclasses import replace

import pytest
from test_performance_learning import result, signal

from lab.portable_gpu import dream_performance_review as review


def test_freeze_is_invariant_to_future_rows_refuses_hidden_device_or_mixed_parent():
    m = review.pl.Learner(signal(1))
    models = {}
    for i in range(1, 9):
        m.observe((result(i, -0.01, device=i),))
        if i in review.TRAIN:
            models[i] = m.branch()
    x = signal(9, device=9)
    future = signal(10, device=9)
    frozen = review.freeze(models, (x, future))
    assert frozen[0] == review.freeze(models, (x,))[0]
    assert frozen[1] == review.freeze(models, (future, x))[0]
    assert [frozen[0][str(k)]["devices"] for k in review.TRAIN] == list(review.TRAIN)
    assert not frozen[0]["8"]["local_device"]
    for bad in [
        (signal(9, device=8),),
        (x, x),
        (x, signal(10, device=10)),
        (x, replace(future, parent="4" * 64)),
    ]:
        with pytest.raises(ValueError):
            review.freeze(models, bad)


def test_one_loss_or_higher_regret_blocks_recommendation():
    def block(i):
        method = {k: float(k == "mae") for k in review.KEYS}
        controls = {k: dict(method) for k in review.CONTROLS}
        return {
            "device": i,
            "rows": [{}],
            "methods": dict(controls, fit8=dict(method, mae=0.0)),
            "brier": 0.25,
            "online_brier": 0.25,
        }

    devices = {i: block(i) for i in range(8)}
    x = review.summarize(devices)
    assert x["research_gate"] and x["paired"]["noise"]["p_one_sided"] == 1 / 256
    assert not x["permission"] and not x["auto_select"]
    copy = deepcopy(devices)
    copy[0]["methods"]["fit8"]["mae"] = 1.0
    # A tie leaves seven non-tied devices. A genuine loss remains in n.
    assert review.summarize(copy)["paired"]["noise"]["p_one_sided"] == 1 / 128
    copy[0]["methods"]["fit8"]["mae"] = 1.01
    assert review.summarize(copy)["paired"]["noise"]["p_one_sided"] == 9 / 256
    assert not review.summarize(copy)["research_gate"]
    devices[0]["methods"]["fit8"]["regret"] = 0.01
    assert not review.summarize(devices)["research_gate"]
    devices[0]["device"] = 2
    with pytest.raises(ValueError):
        review.summarize(devices)
