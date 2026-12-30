"""Credit for a live nomination must survive independent replay and both orders."""

import math

import pytest
from test_ttft_live_feedback import (
    BAD,
    GOOD,
    WINNER,
    _champion,
    _plan,
    _sample,
    _screen,
    _veto,
)

from ironmule import ttft_feedback as learn
from ironmule import ttft_policy as tt
from ironmule._experience_store import encode, sha


def _current():
    champion = _champion()
    champion["runtime"]["live_credit"] = learn.LIVE_CREDIT
    return champion


def _panels(champion, history):
    return _screen(*history, champion=champion)["feedback"]["panels"]


def _pair(champion, own, peer):
    return [
        _veto(_plan(), own, champion=champion),
        _veto(_plan(32), peer, champion=champion),
    ]


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("order", [0, 1])
def test_control_spread_on_either_plan_and_order_blocks_transfer(side, order):
    # The larger drift is on the *other* order than the smallest margin.
    rates = [[(100, 98, 100)] * 2, [(100, 102, 100)] * 2]
    rates[0][order] = (100, 85, 100)
    rates[side][order] = (100, rates[side][order][1], 96)
    old = _champion()
    legacy = _panels(old, _pair(old, *rates))
    assert "live_credit" not in legacy
    assert learn._live_penalty(legacy["live_warnings"], _plan(8, 1)) > 0

    champion = _current()
    panels = _panels(champion, _pair(champion, *rates))
    assert not panels.get("live_warnings")
    assert panels["live_credit"] == {
        "version": "paired-drift-v1",
        "causal_proof": False,
        "decisions": [
            {
                "plan": sha(encode(_plan())),
                "peer": sha(encode(_plan(32))),
                "axis": "stripe",
                "metric": "output_tps",
                "margin": round(math.log(100 / 98), 9),
                "spread": round(math.log(100 / 96), 9),
                "decision": "drift",
            }
        ],
    }


def test_equal_margin_and_spread_is_not_a_signal():
    champion = _current()
    history = _pair(champion, [(100, 95, 100)] * 2, [(95, 102, 100)] * 2)
    panels = _panels(champion, history)
    (row,) = panels["live_credit"]["decisions"]
    assert row["margin"] == row["spread"] == round(math.log(100 / 95), 9)
    assert row["decision"] == "drift"
    assert not panels.get("live_warnings")


@pytest.mark.parametrize("peer, axis", [(_plan(32), "stripe"), (_plan(8, 1), "packed")])
def test_clear_contrast_preserves_the_original_bounded_warning(peer, axis):
    def contrast(c):
        return _panels(
            c, [_veto(_plan(), champion=c), _veto(peer, (GOOD, GOOD), champion=c)]
        )

    legacy = contrast(_champion())
    current = contrast(_current())
    (row,) = current["live_credit"]["decisions"]
    assert row["axis"] == axis and row["decision"] == "keep"
    assert row["margin"] > row["spread"] > 0
    assert current["live_warnings"] == legacy["live_warnings"]
    target = _plan(8, 1) if axis == "stripe" else _plan(32)
    assert learn._live_penalty(current["live_warnings"], target) == round(
        learn.LIMIT / (learn.PRIOR + 1), 9
    )


def test_reversal_at_the_other_corner_blocks_both_axes():
    champion = _current()
    history = [
        _veto(_plan(stripe, packed), (r, r), champion=champion)
        for stripe, packed, r in ((8, 0, BAD), (32, 0, GOOD), (8, 1, GOOD), (32, 1, BAD))
    ]
    panels = _panels(champion, history)
    decisions = panels["live_credit"]["decisions"]
    assert len(decisions) == 4
    assert {row["axis"] for row in decisions} == {"packed", "stripe"}
    assert all(row["decision"] == "conflict" for row in decisions)
    assert not panels.get("live_warnings")


def test_opposing_copy_and_mixed_contrasts_do_not_transfer():
    champion = _current()
    history = [
        _veto(_plan(), champion=champion),
        _veto(_plan(32), (GOOD, GOOD), champion=champion, copy=2),
    ]
    panels = _panels(champion, history)
    decisions = panels["live_credit"]["decisions"]
    assert len(decisions) == 2
    assert {row["metric"] for row in decisions} == {"output_tps", "copy2.output_tps"}
    assert all(row["decision"] == "conflict" for row in decisions)
    assert not panels.get("live_warnings")


@pytest.mark.parametrize("missing", ["live", "panel", "wrong_version"])
def test_credit_requires_the_bound_live_panel(missing):
    champion = _current()
    runtime = champion["runtime"]
    if missing == "live":
        del runtime["profile_live"]
        runtime["profile_mmq"]["version"] = tt.PREFIX_VERSION
    elif missing == "panel":
        del runtime["mixed_policy"], runtime["panel_feedback"]
    else:
        runtime["live_credit"] = "paired-drift-v0"
    with pytest.raises(ValueError):
        _screen(champion=champion)


def test_drift_decision_and_abstention_are_bound_to_the_screen():
    champion = _current()
    history = _pair(champion, [(100, 99, 100)] * 2, [(100, 102, 96)] * 2)
    screen = _screen(*history, champion=champion, tried=(_plan(), _plan(32)))
    screen["live_preflight"] = {}
    while (plan := tt.next_plan(screen)) is not None:
        screen["rows"].append({"plan": plan, "sample": _sample(plan)})
    best = tt.winner(screen)
    assert best == _plan(8, 1)
    tt.validate_screen(screen, best, champion, history=[WINNER, *history])
    panels = screen["feedback"]["panels"]
    (row,) = panels["live_credit"]["decisions"]
    assert row["decision"] == "drift"
    row["decision"] = "keep"
    with pytest.raises(ValueError, match="differs from verified history"):
        tt.validate_screen(screen, best, champion, history=[WINNER, *history])
