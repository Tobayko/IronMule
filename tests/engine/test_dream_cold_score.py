"""One adverse endpoint or one elapsed tie must survive all summaries."""

import pytest

from lab.portable_gpu.dream_cold_score import CELLS, score


def _wave(layout, width, offset):
    jobs = {}
    for i in range(8):
        ticks = [t * 100 + i * 10 + offset for t in range(1, 7)]
        jobs[str(i)] = {
            "slot": i,
            "batch": 0,
            "admit": 0,
            "reason": "eos",
            "ticks": ticks,
            "first": ticks[0] - 1,
            "finished": ticks[-1] + 2,
            "tokens": [1, 2, 3, 4, 5, 0],
        }
    n = 8 if layout == "J" else 6
    return {
        "arm": layout,
        "order": list(jobs),
        "jobs": jobs,
        "calls": [],
        "profile": [],
        "counts": {"prompts": n, "calls": n // 2, "rows": 156 + width * (n - 6)},
        "boundary": 155 + offset,
        "elapsed": 1000 + offset,
    }


def _table():
    return [
        {
            "cell": list(c),
            "arms": {a: _wave(c[2], c[1], i) for i, a in enumerate("CAX")},
        }
        for c in CELLS
    ]


def test_both_controls_and_visible_rate():
    table = _table()
    table.reverse()
    result = score(table)
    assert result["all_clear"] and result["clear"] == result["cells"] == 16
    assert result["vs"]["A"]["elapsed_wins"] == result["vs"]["X"]["clear"] == 16
    assert result["spread"]["median_elapsed_ratio"] == 1002 / 1001
    assert set(result["medians"]) == {"26J", "26S", "55J", "55S"}
    c = result["medians"]["55J"]["C"]
    assert c["tok_s"] == 40_000_000 and c["elapsed"] == 1000
    assert (c["leader"], c["follower"], c["slot6_first"], c["slot7_first"]) == (
        5,
        15,
        160,
        170,
    )


@pytest.mark.parametrize(
    "slot,field,metric",
    [
        (3, "ticks", "first"),
        (0, "finished", "done"),
        (6, "ticks", "first"),
        (7, "finished", "done"),
    ],
)
def test_one_slot_vetoes_even_if_aggregates_improve(slot, field, metric):
    table = _table()
    wave = table[0]["arms"]["C"]
    job = wave["jobs"][str(slot)]
    if field == "ticks":
        job[field][0] += 2
    else:
        job[field] += 2
    if slot >= 6:
        wave["boundary"] += 2  # boundary-relative times hide this regression
    r = score(table)
    assert not r["all_clear"] and r["clear"] == 15
    assert r["vs"]["X"]["clear"] == 16
    assert r["vs"]["A"]["vetoes"][f"slot{slot}_{metric}"] == 1


def test_bad_relative_time_not_hidden_by_earlier_global_delivery():
    table = _table()
    table[0]["arms"]["C"]["boundary"] -= 1
    r = score(table)
    for a in "AX":
        assert r["vs"][a]["worst"]["metric"] == "leader"
        assert r["vs"][a]["worst"]["ns"] == [6, 5]
        assert r["vs"][a]["clear"] == 15


def test_elapsed_strict_on_integers_even_if_rates_round_to_a_tie():
    table = _table()
    arms = table[3]["arms"]
    arms["A"]["elapsed"] = arms["C"]["elapsed"] = 2**55
    arms["X"]["elapsed"] = 2**55 + 1
    r = score(table)
    assert r["vs"]["A"]["vetoes"] == {"elapsed": 1}
    assert r["vs"]["X"]["elapsed_wins"] == 16 and r["clear"] == 15


@pytest.mark.parametrize(
    "damage",
    [
        lambda t: t.pop(),
        lambda t: t.__setitem__(1, t[0]),
        lambda t: t[0]["cell"].__setitem__(0, False),
        lambda t: t[0]["arms"].pop("X"),
        lambda t: t[0]["arms"]["C"].update(arm="C"),
        lambda t: t[0]["arms"]["C"].update(index=0),
        lambda t: t[0]["arms"]["C"].update(boundary=150),
        lambda t: t[0]["arms"]["A"]["jobs"].pop("2"),
        lambda t: t[0]["arms"]["X"]["jobs"]["5"]["ticks"].pop(),
        lambda t: t[0]["arms"]["C"].update(elapsed=1000.0),
    ],
)
def test_fail_closed_on_missing_or_malformed_evidence(damage):
    table = _table()
    damage(table)
    with pytest.raises(ValueError):
        score(table)
