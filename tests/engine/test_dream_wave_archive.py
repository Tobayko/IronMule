"""First-wave projection and review of the two historical G1 controls."""

import pytest

from lab.portable_gpu import dream_wave_archive as wave


def test_replay_preserves_separate_reversal_and_drift():
    report = wave.review(wave.load(), wave.noise.history())
    assert report["counts"] == {"31": 47, "26": 17, "both": 8, "same": 40}
    main, other = report["main"], report["separate"]
    first = main["31"]
    assert (first["pairs"], first["devices"]) == (42, 15)
    assert [r["pairs"] for r in first["by_order"].values()] == [20, 22]
    assert [r["pairs"] for r in first["more_grouped"].values()] == [16, 26]
    latency = first["effects_ms"]["latency55"]
    assert latency["positive_devices"] == 10
    assert latency["device_median"] == pytest.approx(12.086541)
    assert latency["leave_one_range"] == pytest.approx([10.520162, 13.011141])
    assert first["effects_ms"]["ttft55"]["device_median"] == pytest.approx(29.310107)
    assert (
        main["same"]["effects_ms"]["latency55"]["median_abs_within_device"]
        > latency["device_median"]
    )
    assert (other["31"]["pairs"], other["31"]["devices"]) == (5, 2)
    assert other["31"]["effects_ms"]["latency55"]["leave_one_range"][1] < 0
    assert other["26"]["pairs"] == 0 and "effects_ms" not in other["26"]
    assert not any(
        report[k]
        for k in (
            "g2",
            "launch_authorized",
            "serving_authorized",
            "cause_proven",
            "rank_change",
        )
    )


def test_pins_reject_clock_swaps_relabelled_trials_and_untrusted_zip():
    http, data = wave.noise.history(), wave.load()
    controls = data["controls"]
    controls[next(iter(controls))].reverse()
    with pytest.raises(ValueError, match="input digests"):
        wave.review(data, http)
    http["main"][0]["attempts"][0]["rounds"][0]["mixed_requests"].reverse()
    with pytest.raises(ValueError, match="input digests"):
        wave.review(wave.load(), http)
    with pytest.raises(ValueError, match="bundle"):
        list(wave._extract(b"not a zip", http["main"][0]))


def test_six_rectangles_with_repeated_lengths_require_unique_inverse():
    widths = [55] * 5 + [31] * 4 + [30] * 3 + [26] * 2 + [35, 27]
    assert wave._missing(widths, 5, 10, 394) == {31}
    assert wave._missing(widths, 4, 8, 342) == {26, 31}
    with pytest.raises(ValueError, match="non-pair"):
        wave._missing(widths, 5, 11, 394)
    with pytest.raises(ValueError, match="ambiguous"):
        wave._missing(widths, 5, 10, 395)
    # Either 26 + 31 or 27 + 30. A matching row count alone cannot identify the pair.
    alternatives = [26, 31, 27, 30, 40, 50]
    with pytest.raises(ValueError, match="ambiguous"):
        wave._missing(
            alternatives * 2 + [52, 53, 54, 55], 4, 8, 2 * (sum(alternatives) - 57)
        )


def test_control_orientation_comes_from_coverage_never_from_timings():
    period = wave.noise.history()["main"][0]["attempts"][0]["rounds"][0]
    full = {"calls": 6, "prompts": 12, "rows": 456, "depth": 1, "first_us": 1000}
    missing = dict(full, calls=5, prompts=10, rows=394)
    a = wave._pair(period, [full, missing], "card")
    b = wave._pair(period, [missing, full], "card")
    assert a["group"] == b["group"] == "31"
    assert (a["more_grouped"], b["more_grouped"]) == ("A", "AA")
    for k in ("ttft16", "latency16", "ttft55", "latency55"):
        assert a["effects"][k] == -b["effects"][k]
    crossed = wave._pair(period, [dict(missing, rows=404), missing], "card")
    assert crossed["group"] == "both" and crossed["more_grouped"] == "drift"
    assert wave._pair(period, [full, full], "card")["group"] == "same"


def test_fifo_requires_contiguous_history_and_matching_first_wave_counters():
    old = {
        "depth": 16,
        "capacity": 16,
        "joined": 0,
        "streamed": 0,
        "limit_ms": 0,
        "waited_us": 0,
        "first_us": None,
        "drained": 0,
        "scan_us": None,
        "drain_us": None,
        "drain_gaps_us": [],
    }
    new = dict(old, depth=1, streamed=15, first_us=102)
    prior = {
        "version": wave.arrival_policy.DRAIN,
        "groups": 1,
        "covered": 16,
        "events": [old],
        "drain_checks": 0,
        "drained": 0,
    }
    after = dict(prior, groups=2, covered=32, events=[old.copy(), new])
    prefill = {"enabled": True, "mode": "all", "calls": 8, "prompts": 16, "rows": 2384}
    previous = {
        "prefill": prefill,
        "compact": 8,
        "requests": {"completed": 16},
        "arrivals": prior,
        "fallback": 0,
    }
    current = dict(
        previous,
        compact=70,
        requests={"completed": 32},
        arrivals=after,
        prefill=dict(prefill, calls=14, prompts=28, rows=2840),
    )
    widths = [55] * 5 + [31] * 4 + [30] * 3 + [26] * 2 + [35, 27]
    requests = [
        {"prompt_tokens": w, "completion_tokens": 2 if i == 0 else 4}
        for i, w in enumerate(widths)
    ]
    result = {
        "copy_waves": [{"worker": previous}],
        "quality_waves": [{"worker": current, "requests": requests, "elapsed_s": 1.0}],
    }
    assert wave._control(result) == {
        "depth": 1,
        "first_us": 102,
        "calls": 6,
        "prompts": 12,
        "rows": 456,
    }
    after["events"][0]["depth"] = 15
    with pytest.raises(ValueError, match="observation changed"):
        wave._control(result)
    after["events"][0]["depth"] = 16
    current["compact"] -= 1
    with pytest.raises(ValueError, match="telemetry"):
        wave._control(result)
