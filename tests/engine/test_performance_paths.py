"""Prevent counting waiting users as a serial saving or hidden GPU work."""

import pytest
from test_performance_metrics import wave

from ironmule import performance_paths as paths


def test_longest_request_switches_after_ttft_improvement_and_join_recomputes():
    group = wave((90, 100, 2, True), (5, 95, 12, True))
    r = paths.wave(group)
    assert r["wall_ns"] == 100_000_000 and r["summed_request_ns"] == 195_000_000
    assert r["between_phases_ns"] == 85_000_000
    first, last = r["scenario"].values()
    assert first["observed_one_longest_request_ns"] == 90_000_000
    assert first["exclusive_ns"] == 5_000_000 and first["elimination_ns"] == 10_000_000
    assert first["halving_ns"] == 7_500_000
    assert last["halving_ns"] == 5_000_000
    assert r["uncovered_ns"] == 0 and last["elimination_ns"] == 10_000_000


def test_serial_waves_are_disjoint_and_unobserved_time_remains_unexplained():
    single = wave((10, 10, 1, True), extra=0.001)
    pair = wave((20, 30, 3, True), (2, 40, 4, True))
    report = paths.panel(
        {"copy_waves": [pair, single, pair], "quality_waves": [single, pair]}
    )
    x = paths.summary(report)
    assert (
        x["wall_ns"] == 142_000_000
        and x["requests"] == 8
        and x["uncovered_ns"] == 2_000_000
    )
    assert sum(x["widths_ns"].values()) + sum(x["mixed_ns"]) == x["wall_ns"]
    assert x["widths_ns"]["1"] == 11_000_000 and x["widths_ns"]["2"] == 80_000_000
    assert report["gpu_ns"] is report["internal_dependencies"] is None
    with pytest.raises(ValueError):
        paths.panel({"copy_waves": [], "quality_waves": [pair]})
    with pytest.raises(ValueError):
        paths.merge([dict(paths.wave(single), wall_ns=100)])
