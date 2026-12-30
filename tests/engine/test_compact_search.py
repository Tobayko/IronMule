"""Instrument the selection path with synthetic clocks only. No speed claims."""

from hashlib import sha256
from itertools import product

import pytest

from lab.portable_gpu import dream_compact_learn as contest
from lab.portable_gpu import dream_compact_study as study

audit = study.audit


def _screen(forward):
    # Penalize exactly one order of the nominated arm at width 72.
    # A different arm passes the whole panel but cannot replace the nominee.
    values = {}
    for i in contest.VALID if forward else contest.TRAIN:
        values[i] = []
        for k, (_, m, n) in enumerate(audit.SHAPES):
            group = []
            for j in range(n):
                events = []
                for pos, a in enumerate(audit.schedule("timed", i, k, j)):
                    t = 1000 if not a else 698 + 10 * a
                    if (i, k, j, a, pos % 6) == (10, 0, 3, 1, 3):
                        t = 1001
                    work = 2 * audit.accounting(audit.WIDTHS[i], a, m)[1] if a else 0
                    events.append([a, t, t + 1, t - 4, 2, work, t + 10, t + 12])
                group.append(events)
            values[i].append(group)
    return study.screen(values, forward=forward)[0]


def test_attempts_charge_both_counterorders_and_never_adopt_a_holdout_winner():
    hw, design = [sha256(i).hexdigest() for i in (b"example", b"fixture")]
    training = _screen(False)
    plan, state = contest.freeze(training, hw, design)
    assert plan["nominated"] == [1, 1]
    assert [g["samples"] for g in plan["forecasts"]["learning"]] == [32, 64, 128]
    assert plan["forecasts"]["learning"][-1]["model"] == contest.sha(
        contest.encode(state["ridge"])
    )
    forward = _screen(True)
    table = study.response(forward)
    with pytest.raises(ValueError):
        contest.seed(table, hw, design)
    assert not table[10, 0, 1].success and table[10, 0, 2].success
    assert table[10, 0, 1].saving > 0.04 and table[10, 0, 1].worst < 0
    assert (
        sum(x.elapsed for x in table.values())
        == forward["acquisition_ns"]
        > forward["measured_ns"]
    )
    result, traces = contest.replay(training, forward, plan, state)
    assert result["vetoed_cases"] == [[10], []]
    assert result["primary_for_integration"] is None
    assert result["secondary_transfer_only"] == 1
    assert not any(result[k] for k in ("adopt", "g2", "training_from_holdout"))
    for item in traces:
        i, k = item["case"], item["kind"]
        assert len(item["methods"]["random"]) == 336
        unit = (120 + 20 * audit.WIDTHS[i]) * 1_000_000 * audit.SHAPES[k][2] // 8
        assert contest.Load(i, k).unit_ns == unit
        for group in item["methods"].values():
            for path in group:
                assert path["cap"] == 3 * unit
                arms = [v["arm"] for v in path["actions"]]
                assert len(arms) == len(set(arms)) <= 3
                assert path["spent"] == sum(table[i, k, a].elapsed for a in arms)
    curve = result["audit"]["learning"]
    assert curve["predictions"] == 384 and len(curve["scores"]) == 11
    forecasts = plan["forecasts"]["learning"]
    forecasts[0]["rows"][0]["prediction"]["saving"] += 1
    with pytest.raises(ValueError):
        contest.replay(training, forward, plan, state)


def test_partial_or_repeated_predictions_cannot_improve_the_learning_curve():
    table = study.response(_screen(True))
    assert set(table) == set(product(contest.VALID, range(2), contest.ARMS))
    with pytest.raises(ValueError):
        contest.effects.curve(
            [{"samples": n, "rows": []} for n in (32, 64, 128)], table
        )
    # Reject interpolation of incompatible holdout features and fake widths.
    for bad in (False, -1, 16, 2.0):
        with pytest.raises(ValueError):
            contest.Load(bad, 0)
