"""Adversarial examples for warm traffic claims. No performance samples."""

from copy import deepcopy
from decimal import Decimal
from statistics import median

import pytest

from lab.portable_gpu import paired_tradeoffs as trade


def rows():
    quality = {
        f"x:{group}-{i}": True
        for group in ("facts", "arithmetic", "extraction")
        for i in range(6)
    }
    right = []
    for i, t in enumerate((2.0, 1.0, 4.0)):
        right.append(
            {
                "repeat": i,
                "concurrency": 2,
                "requests": 8,
                "generation": [[32, "length"] for _ in range(8)],
                "completion_tokens": 256,
                "wall_s": t,
                "quality": {"answers": quality.copy()},
                "requests_per_second": 8 / t,
                "tokens_per_second": 256 / t,
                "tpot_censored_requests": 0,
                "gaps_censored_requests": 0,
                **{k: 8 for k in trade.WAITS + trade.STREAM},
            }
        )
    left = deepcopy(right)
    for r in left:
        r["requests_per_second"] *= 2
        r["tokens_per_second"] *= 2
        r["wall_s"] /= 2
        for key in trade.WAITS + trade.STREAM:
            r[key] /= 2
    return left, right


def test_elapsed_cost_and_order_cannot_be_substituted_by_a_median():
    a, b = rows()
    rate = Decimal("0.6")
    cell = trade._panel(a, b, rate, True)
    timing = cell["timed"]["vllm"]
    assert timing["tokens"] == 768 and timing["seconds"] == 7
    assert timing["projected_usd_per_million"] == pytest.approx(
        0.6 * 7 / 3600 * 1e6 / 768
    )
    assert timing["projected_usd_per_million"] != pytest.approx(
        0.6 * 1e6 / 3600 / median(r["tokens_per_second"] for r in b)
    )
    assert cell["nondominated_on_recorded_axes"] == ["ironmule"]
    assert cell["round_reasons"] == [[], [], []]
    assert trade._timed(b, None)["projected_usd_per_million"] is None
    with pytest.raises(ValueError, match="round order"):
        trade._panel(a, b[:2], rate, True)
    with pytest.raises(ValueError, match="round order"):
        trade._panel(a, b[::-1], rate, True)
    a[1]["concurrency"] = 4
    with pytest.raises(ValueError, match="mixed loads"):
        trade._panel(a, b, rate, True)


@pytest.mark.parametrize(
    "price", [True, Decimal("NaN"), Decimal(-1), Decimal("Infinity"), Decimal(0)]
)
def test_invalid_tariffs_are_not_free_inference(price):
    with pytest.raises(ValueError):
        trade._timed(rows()[0], price)


def test_same_grade_total_can_lose_a_specific_answer():
    left, right = rows()
    left[1]["quality"]["answers"]["x:facts-0"] = False
    right[1]["quality"]["answers"]["x:facts-1"] = False
    cell = trade._panel(left, right, None, True)
    assert cell["lost"] == cell["gained"] == 1
    assert cell["round_reasons"] == [[], ["quality_regressed"], []]
    assert cell["nondominated_on_recorded_axes"] == ["ironmule", "vllm"]
    for i in range(6):
        right[2]["quality"]["answers"][f"x:extraction-{i}"] = False
    assert trade._panel(left, right, None, True)["round_reasons"][2] == [
        "uninformative_quality_reference"
    ]


def test_one_slow_tail_survives_the_median_and_the_reader_rejects_a_forged_win():
    a, b = rows()
    a[-1]["ttft_p95_ms"] = 16
    cell = trade._panel(a, b, None, True)
    axis = cell["paired"]["ttft_p95_ms"]
    assert axis["ratios"] == [0.5, 0.5, 2] and axis["median"] == 0.5
    assert cell["nondominated_on_recorded_axes"] == ["ironmule", "vllm"]
    assert cell["round_reasons"] == [[], [], ["first_token_regressed"]]
    issued = {
        "reasons": ["first_token_regressed"],
        "status": "does_not_qualify",
        "lost_answers": 0,
        "faster_on_all_metrics": False,
    }
    verdict = {
        "comparisons": [
            {"repeat": i, "concurrency": 2, "reasons": why}
            for i, why in enumerate(cell["round_reasons"])
        ],
        "by_opponent": {"vllm": {"by_concurrency": {"2": issued}}},
    }
    trade._cross_check({"verdict": verdict}, 2, cell)
    issued["status"] = "qualifies"
    with pytest.raises(ValueError, match="load verdict"):
        trade._cross_check({"verdict": verdict}, 2, cell)
    issued.update(status="does_not_qualify", faster_on_all_metrics=True)
    with pytest.raises(ValueError, match="strict verdict"):
        trade._cross_check({"verdict": verdict}, 2, cell)


def test_missing_streams_or_a_changed_stop_cannot_win_a_projection():
    a, b = rows()
    a[0]["tpot_censored_requests"] = 1
    partial = trade._panel(a, b, None, True)
    assert not set(trade.STREAM).intersection(partial["paired"])
    assert partial["nondominated_on_recorded_axes"] is None
    deploy = trade._panel(a, b, None, False)
    assert deploy["round_reasons"] is None and "status" not in deploy
    a[2]["generation"][2][1] = "stop"
    for same in (False, True):
        unequal = trade._panel(a, b, None, same)
        assert not unequal["paired"] and unequal["matched_rounds"] == [
            True,
            True,
            False,
        ]
        assert unequal["nondominated_on_recorded_axes"] is None
