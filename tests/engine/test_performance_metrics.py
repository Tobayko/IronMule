"""Independent time, quality, energy and two-order frontier invariants."""

from copy import deepcopy

import pytest

from ironmule.performance_metrics import (
    BASIC,
    ORDERS,
    Service,
    Window,
    binding,
    frontier,
    measure,
)


def wave(*data, extra=0):
    return {
        "width": len(data),
        "elapsed_s": max(q[1] for q in data) / 1000 + extra,
        "requests": [
            {"ttft_ms": f, "latency_ms": e, "completion_tokens": n, "correct": ok}
            for f, e, n, ok in data
        ],
    }


SCOPE = "3" * 64
SERVICE = Service(20, 300, "test")


def test_goodput_counts_both_objectives_all_time_and_requests():
    waves = [
        wave(
            (20, 300, 9, True),
            (21, 220, 10, True),
            (12, 301, 7, True),
            (10, 100, 11, False),
            extra=0.099,
        ),
        wave((5, 100, 1, True)),
    ]
    x = measure(waves, SERVICE)
    assert x["elapsed_s"] == pytest.approx(0.5)
    assert x["ttft_p50_ms"] == 12 and x["latency_p50_ms"] == 220
    assert x["latency_max_ms"] == 301 and x["widths"] == [1, 4]
    assert x["good_tokens"] == 10 and x["good_requests"] == 2
    assert x["output_tps"] == pytest.approx(76) and x["goodput_tps"] == pytest.approx(
        20
    )
    assert x["accuracy"] == 0.8
    tail = [wave((i, 10 * i, 1, True)) for i in range(1, 21)]
    x = measure(tail)
    assert (
        x["ttft_p50_ms"] == 10.5
        and x["latency_p95_ms"] == 190
        and x["ttft_max_ms"] == 20
    )
    assert (
        x["goodput_tps"]
        is x["micro_usd"]
        is x["peak_bytes"]
        is x["tokens_per_joule"]
        is None
    )
    for bad in [
        dict(tail[0], elapsed_s=0.009),
        dict(tail[0], width=True),
        wave((11, 10, 1, True)),
        wave((1, 10, True, True)),
        wave((float("nan"), 10, 1, True)),
        wave((1, 10, 2, 1)),
    ]:
        with pytest.raises(ValueError):
            measure([bad])


def test_meter_requires_matching_interval_and_cannot_turn_a_reset_into_savings():
    waves = [wave((30, 200, 30, True), (1, 100, 20, True))]
    key = binding(SCOPE, waves)
    meter = Window(key, "c" * 64, 1024, 100, (2300, 4300))
    x = measure(waves, SERVICE, scope=SCOPE, window=meter)
    assert (
        x["peak_bytes"] == 1024
        and x["usd_per_million"] == 2
        and x["usd_per_good_million"] == 5
    )
    assert x["tokens_per_joule"] == 25 and x["good_tokens_per_joule"] == 10
    for invalid in [(99, 0), (0, 0), (False, 100), (99, 100.0)]:
        with pytest.raises(ValueError):
            Window(key, "c" * 64, counter_mj=invalid)
    for scope, ws in [(SCOPE, waves * 2), ("a" * 64, waves), (None, waves)]:
        with pytest.raises(ValueError):
            measure(ws, SERVICE, scope=scope, window=meter)
    no = measure(
        waves,
        Service(0.1, 1, "miss"),
        scope=SCOPE,
        window=Window(key, "c" * 64, micro_usd=0),
    )
    assert (
        no["usd_per_million"] == no["goodput_tps"] == 0
        and no["usd_per_good_million"] is None
    )


def test_tradeoff_holds_in_second_order_missing_meters_and_foreign_workloads_excluded():
    def arm(t, u):
        return {
            "scope": SCOPE,
            "quality": True,
            "orders": {
                k: {
                    "2": measure(
                        [wave((x, x * 10, 3, True), (x, x * 10, 4, True))], SERVICE
                    )
                }
                for k, x in zip(ORDERS, (t, u), strict=True)
            },
        }

    data = {
        "fast": arm(1, 12),
        "steady": arm(10, 10),
        "slow": arm(11, 13),
        "bad": dict(arm(1, 1), quality=False),
    }
    report = frontier(data)
    assert report["front"] == ["fast", "steady"] and report["dominated_by"]["slow"] == [
        "fast",
        "steady",
    ]
    assert report["excluded"] == {"bad": ["quality"]} and report["promote"] is False
    assert frontier(data, objectives=(*BASIC, "peak_bytes"))["front"] == []
    for target in ["scope", "order", "loads", "slo", "nan"]:
        copy = deepcopy(data)
        orders = copy["slow"]["orders"]
        if target == "scope":
            copy["slow"]["scope"] = "a" * 64
        if target == "order":
            del orders[ORDERS[1]]
        if target == "loads":
            orders[ORDERS[1]]["4"] = orders[ORDERS[1]].pop("2")
        if target == "slo":
            orders[ORDERS[1]]["2"]["service"][2] = 400
        if target == "nan":
            orders[ORDERS[1]]["2"]["ttft_max_ms"] = float("nan")
        with pytest.raises(ValueError):
            frontier(copy)
