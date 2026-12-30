"""CPU-only live panel feedback. A nomination is never an approval."""

import pytest
from test_ttft_policy import _per_request

from ironmule import ttft_feedback as learn
from ironmule import ttft_policy as tt
from ironmule._experience_store import encode, sha

PARENT = "a" * 64
WINNER = {"status": "passed", "active": PARENT, "champion": "origin"}
BAD = (100.0, 70.0, 99.0)
GOOD = (100.0, 101.0, 99.0)


def _champion():
    runtime = {
        "profile_live": {
            "version": "live-y-recheck-v1",
            "ticket": "c" * 64,
            "study": "d" * 64,
            "tip": "e" * 64,
        },
        "profile_mmq": {"version": tt.LIVE_VERSION},
        "profile_pair": {"build": "1" * 64, "panel": "2" * 64},
        "short_wave": tt.SHORT_WAVE,
        "before_send": tt.BEFORE,
        "paired_prefix": tt.PREFIX,
        "ttft_feedback": learn.VERSION,
        "panel_feedback": learn.PANELS,
        "mixed_policy": tt.MIXED,
    }
    return {"runtime": runtime, "binary": {"libggml-cuda.so": "b" * 64}}


def _plan(stripe=8, packed=0, **changes):
    return dict(tt.DEFAULT, stripe=stripe, packed=packed, burst=1, **changes)


def _sample(plan):
    sample = _per_request(plan)
    sample.update(
        decode=[10.0] * 10,
        staggered=[
            {
                "split": k,
                "release_ns": 2,
                "elapsed_ns": 6,
                "first_ns": [1] * 16,
                "finish_ns": [4] * 16,
            }
            for k in (2, 7)
        ],
        short_wave=[[26, 1, 6], [55, 2, 7]],
    )
    if plan["burst"]:
        sample["prefix_dispatch"] = {"steps": 1, "j8": 78, "j16": 0}
    return sample


def _screen(*history, champion=None, active=PARENT, tried=()):
    return tt.start(
        champion or _champion(),
        [{"strategy": p} for p in tried],
        protocol=tt.POOLED,
        active=active,
        history=[WINNER, *history],
    )


def _veto(plan, rates=(BAD, BAD), *, champion=None, copy=None):
    s = _screen(champion=champion)
    s["rows"] = [
        {"plan": p, "sample": _sample(p)} for p in (tt.DEFAULT, plan, tt.DEFAULT, plan)
    ]
    comparisons = [
        {
            "order": label,
            "performance": {
                str(w): {
                    metric: {
                        "candidate": 0.5 if w == copy and metric == "output_tps" else 1,
                        "stronger_control": 1,
                        "A": 1,
                        "AA": 1,
                    }
                    for metric in learn.METRICS
                }
                for w in learn.WIDTHS
            },
            "quality": {
                arm: {
                    **dict.fromkeys(learn.CAPACITY, 100.0),
                    "output_tps": r[i],
                    "ttft_p50_ms": 1.0,
                    "ttft_p95_ms": 1.0,
                }
                for i, arm in enumerate(("A", "B", "AA"))
            },
        }
        for r, label in zip(rates, ("A,B,AA", "B,A,AA"), strict=True)
    ]
    return {
        "strategy": sha(encode(plan)),
        "feedback": learn.observation(s, plan, _sample(plan), comparisons),
        "status": "veto",
        "champion": PARENT,
        "active": PARENT,
    }


def _warnings(*history, **kwargs):
    return _screen(*history, **kwargs)["feedback"]["panels"].get("live_warnings", [])


def _complete(*history):
    s = _screen(*history, tried=(_plan(), _plan(32)))
    s["live_preflight"] = {}  # verified separately by the worker, not used for ranking
    while (p := tt.next_plan(s)) is not None:
        s["rows"].append({"plan": p, "sample": _sample(p)})
    return s


def test_live_vetoes_change_unseen_ranking_and_are_independently_replayed():
    history = [_veto(_plan()), _veto(_plan(32), (GOOD, GOOD))]
    assert tt.winner(_complete()) == _plan(8, 1)
    screen = _complete(*history)
    best = tt.winner(screen)
    assert best == _plan(32, 1)
    tt.validate_screen(screen, best, _champion(), history=[WINNER, *history])
    warnings = screen["feedback"]["panels"]["live_warnings"]
    assert warnings == [
        {
            "axis": "stripe",
            "plan": _plan(),
            "peer": history[1]["strategy"],
            "metric": "output_tps",
            "risk": round(learn.LIMIT / (learn.PRIOR + 1), 9),
        }
    ]
    warnings[0]["risk"] = 0.0
    with pytest.raises(ValueError, match="differs from verified history"):
        tt.validate_screen(screen, best, _champion(), history=[WINNER, *history])


@pytest.mark.parametrize(
    "peer,risky,safe,axis",
    [
        (_plan(32), _plan(8, 1), _plan(32, 1), "stripe"),
        (_plan(8, 1), _plan(32), _plan(32, 1), "packed"),
    ],
)
def test_one_factor_only_transfers_to_untested_corner(peer, risky, safe, axis):
    warnings = _warnings(_veto(_plan()), _veto(peer, (GOOD, GOOD)))
    assert warnings[0]["axis"] == axis
    assert learn._live_penalty(warnings, risky) > 0
    for other in (_plan(), peer, safe, dict(risky, rows=4), dict(risky, graph=1)):
        assert learn._live_penalty(warnings, other) == 0


@pytest.mark.parametrize(
    "own,peer",
    [
        ((BAD, GOOD), (GOOD, GOOD)),  # one order only
        ((GOOD, BAD), (GOOD, GOOD)),
        (((100, 90, 80),) * 2, (GOOD, GOOD)),  # weaker control beats the attribution
        ((BAD, BAD), ((100, 80, 120),) * 2),  # control intervals overlap
        ((BAD, BAD), ((50, 69, 50),) * 2),  # absolute rate is higher
        ((BAD, BAD), (BAD, BAD)),  # no difference
    ],
)
def test_both_orders_both_controls_and_absolute_loss_required(own, peer):
    assert not _warnings(_veto(_plan(), own), _veto(_plan(32), peer))


def test_different_capacity_losses_across_orders_cannot_be_pooled():
    veto = _veto(_plan())
    rates = veto["feedback"]["live_capacity"]["orders"][1]["rates"]
    rates[0], rates[1] = rates[1], rates[0]
    assert not _warnings(veto, _veto(_plan(32), (GOOD, GOOD)))


def test_no_attribution_with_one_veto_two_factors_or_another_parent():
    veto = _veto(_plan())
    peer = _veto(_plan(32), (GOOD, GOOD))
    assert not _warnings(veto)
    assert not _warnings(veto, _veto(_plan(32, 1), (GOOD, GOOD)))
    assert not _warnings(veto, _veto(_plan(32, rows=4), (GOOD, GOOD)))
    assert not _warnings(veto, dict(peer, status="invalid"))
    assert not _warnings(veto, dict(peer, status="revoked"))
    fresh = "7" * 64
    assert not _warnings(veto, peer, dict(WINNER, active=fresh), active=fresh)
    champion = _champion()
    champion["runtime"]["profile_live"]["ticket"] = "8" * 64
    assert not _warnings(veto, peer, champion=champion)


def test_repeated_swapped_or_corrupted_veto_is_rejected():
    veto = _veto(_plan())
    with pytest.raises(ValueError, match="repeated"):
        _warnings(veto, veto)
    with pytest.raises(ValueError, match="unbound"):
        _warnings(dict(veto, strategy=sha(encode(_plan(32)))))
    wrong = dict(veto, feedback=dict(veto["feedback"], context="0" * 64))
    with pytest.raises(ValueError, match="unbound live capacity context"):
        _warnings(wrong)
    row = veto["feedback"]["live_capacity"]
    row["orders"].reverse()
    with pytest.raises(ValueError, match="orders"):
        _warnings(veto)
    row["orders"].reverse()
    for bad in (True, 0, -1, float("nan"), float("inf")):
        row["orders"][0]["rates"][0][2] = bad
        with pytest.raises(ValueError, match="orders"):
            _warnings(veto)


def test_common_latency_error_does_not_erase_a_distinct_capacity_warning():
    history = [_veto(_plan()), _veto(_plan(32), (GOOD, GOOD))]
    for veto in history:
        for order in veto["feedback"]["orders"]:
            order[0] = -0.5
    model = _screen(*history)["feedback"]

    def penalty(plan):
        return learn.penalty(
            model, [_sample(plan)], [_sample(tt.DEFAULT)], burst=1, plan=plan
        )

    assert penalty(_plan(8, 1)) > penalty(_plan(32, 1)) > 0


def test_legacy_prefix_does_not_change_its_feedback_protocol():
    assert "live_warnings" not in _screen()["feedback"]["panels"]
    champion = _champion()
    del champion["runtime"]["profile_live"]
    champion["runtime"]["profile_mmq"]["version"] = tt.PREFIX_VERSION
    veto = _veto(_plan(), champion=champion)
    assert "live_capacity" not in veto["feedback"]
    assert "live_warnings" not in _screen(veto, champion=champion)["feedback"]["panels"]


@pytest.mark.parametrize("width", (2, 4))
def test_identify_copy_bottleneck_even_with_healthy_mixed_rates(width):
    loser = _veto(_plan(), (GOOD, GOOD), copy=width)
    peer = _veto(_plan(32), (GOOD, GOOD))
    (row,) = _warnings(loser, peer)
    assert row["metric"] == f"copy{width}.output_tps"
    assert tt.winner(_complete(loser, peer)) == _plan(32, 1)
    rates = loser["feedback"]["live_capacity"]["orders"][1]["rates"]
    rates[-1], rates[-2] = rates[-2], rates[-1]
    assert not _warnings(loser, peer)
    rates.pop()
    with pytest.raises(ValueError, match="orders"):
        _warnings(loser, peer)
