"""Only the local, repeated HTTP slowdown may change the next trial's admission ranking."""
import copy
import math

import pytest
from test_ttft_policy import _per_request

from ironmule import ttft_feedback as learn
from ironmule import ttft_policy as search

PARENT = "a"*64
FIRST = {"champion": "origin", "active": PARENT, "status": "passed"}
G1 = {"binary": {"gpu": "b"*64}, "runtime": {"ttft_feedback": learn.VERSION, "panel_feedback": learn.PANELS}}


def _screen(history, champion=G1):
    return search.start(champion, [], protocol=search.POOLED, active=PARENT, history=history)


def _veto():
    s = _screen([FIRST])
    plan = dict(search.DEFAULT, burst=1, stripe=32)
    for p in (s["baseline"], plan, s["baseline"], plan):
        s["rows"].append({"plan": p, "sample": _per_request(p)})
    orders = []
    for arm in ("A", "AA"):
        quality = {key: {"ttft_p50_ms": 80 if arm == key else 100, "ttft_p95_ms": 150} for key in ("A", "B", "AA")}
        perf = {str(w): {name: {"candidate": 103 if w == 8 and name == "ttft_p50_ms" else 100,
                               "stronger_control": 100} for name in learn.METRICS} for w in learn.WIDTHS}
        orders.append({"quality": quality, "performance": perf})
    observation = learn.observation(s, plan, _per_request(plan), orders)
    return {"champion": PARENT, "active": PARENT, "strategy": "d"*64, "status": "veto", "feedback": observation}


def test_mixed_and_width_risk_survive_header_edit_without_rewards_or_authority():
    veto = _veto()
    f = veto["feedback"]
    assert f["panels"]["mixed"] == [[round(math.log(.8), 9), 0.]]*2
    f["context"] = "0"*64  # previous header is no longer the one being proposed
    screen = _screen([FIRST, veto])
    model = screen["feedback"]
    assert model["trials"] == 0 and model["panels"]["counts"] == [0, 1]
    correction = model["panels"]["correction"]
    assert correction[0] == [0.]*10
    assert correction[1] == pytest.approx([0.]*4 + [math.log(1.03)/5] + [0.]*3 + [learn.LIMIT/5, 0.], abs=1e-8)
    sample = _per_request(search.DEFAULT)
    assert learn.penalty(model, [sample], [sample], burst=1) > .03
    assert learn.penalty(model, [sample], [sample], burst=0) == 0
    assert _screen([veto, FIRST])["feedback"]["panels"]["counts"] == [0, 0]
    assert _screen([veto], dict(G1, hardware={"gpu": "other"}))["feedback"]["panels"]["counts"] == [0, 0]
    with pytest.raises(ValueError, match="repeated"):
        _screen([veto, veto])


def test_one_order_is_insufficient_and_invalid_panels_are_rejected():
    example = _veto()
    panel = example["feedback"]["panels"]
    panel["mixed"][0][0] = 0.
    assert _screen([example])["feedback"]["panels"]["correction"][1][8] == 0.
    for field, value in (("mixed", [[0., 0.]]), ("direct", [math.inf]*10), ("burst", True)):
        bad = copy.deepcopy(example)
        bad["feedback"]["panels"][field] = value
        with pytest.raises(ValueError, match="panel"):
            _screen([bad])


def test_replay_rejects_rewritten_admission_risk_and_changed_ranking():
    history = [FIRST, _veto()]
    winners = []
    for rows in ([FIRST], history):
        s = _screen(rows)
        while (p := search.next_plan(s)) is not None:
            sample = _per_request(p)
            sample["decode"] = [9.5 - .1*p["burst"]]*10
            s["rows"].append({"plan": p, "sample": sample})
        plan = search.winner(s)
        search.validate_screen(s, plan, G1, history=rows)
        winners.append(plan["burst"])
    assert winners == [1, 0]
    s["feedback"]["panels"]["correction"][1][8] = 0.
    with pytest.raises(ValueError, match="history"):
        search.validate_screen(s, plan, G1, history=history)
