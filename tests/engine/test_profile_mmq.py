"""The profiler may select a specialization. It never supplies CUDA text."""
import os
from pathlib import Path

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import (
    layout_lab,
    layout_oracle,
    paired_35b,
    profile_mmq,
    short_oracle,
)


def _report(width):
    name = f"void mul_mat_q<(ggml_type)12, {width}, false, (ggml_prec)30, true, false>(char const*)"
    return {"next_investigation": {"family": "MMQ", "symbol": name, "support": {"7+9": 0.3}},
            "waves": {f"{seed}-7+9": {"phases": {"prefill": {
                "unique_leader": True, "leader": name, "leading_shapes": [{"grid": [318, 8, 1], "block": [32, 8, 1]}]
            }}} for seed in paired_35b.SEEDS}}


@pytest.mark.parametrize("width", (8, 16))
def test_requires_matching_fused_type_grid_and_two_seeds(width):
    report = _report(width)
    assert profile_mmq.select(report) == width
    report["waves"]["44117-7+9"]["phases"]["prefill"]["leading_shapes"][0]["grid"][1] = 4
    assert profile_mmq.select(report) is None
    report = _report(width)
    report["waves"]["44021-7+9"]["phases"]["prefill"]["unique_leader"] = False
    assert profile_mmq.select(report) is None
    assert profile_mmq.select(_report(32)) is None
    assert profile_mmq.select({"next_investigation": None}) is None


@pytest.mark.parametrize("change", ["nonfusion", "other-type", "force-tiling", "fallback"])
def test_foreign_specialization_is_not_eligible(change):
    report = _report(8)
    pattern, value = {"nonfusion": ("true, false>", "false, false>"), "other-type": ("type)12", "type)13"),
                      "force-tiling": ("true, false>", "true, true>"), "fallback": ("8, false", "8, true")}[change]
    plan = report["next_investigation"]
    plan["symbol"] = plan["symbol"].replace(pattern, value)
    for row in report["waves"].values():
        row["phases"]["prefill"]["leader"] = plan["symbol"]
    assert profile_mmq.select(report) is None


def _fixture(width):
    grid = ([318, 8, 1, 32, 8, 1, short_oracle.SHARED] if width == 8
            else [405, 8, 1, 32, 8, 1, layout_oracle.SHARED])
    values = {"A": 10, "AA": 9, "B": 8}
    return [[{"name": arm, "timings": [{"launch": list(grid), "us": [values[arm]] * 41} for _ in range(3)]}
             for arm in order] for order in layout_oracle.ORDERS]


@pytest.mark.parametrize("width", (8, 16))
def test_worst_stratum_in_either_order_can_veto(width):
    periods = _fixture(width)
    assert profile_mmq._score(width, periods) == pytest.approx(1 - 8 / 9)
    periods[1][0]["timings"][2]["us"] = [9.5] * 41
    assert profile_mmq._score(width, periods) < 0


@pytest.mark.parametrize("damage", [
    lambda a: a[1].reverse(),
    lambda a: a.pop(),
    lambda a: a[0][0]["timings"].pop(),
    lambda a: a[1][1]["timings"][0]["us"].pop(),
    lambda a: a[0][1]["timings"][0]["launch"].__setitem__(1, 1),
    lambda a: a[1][2]["timings"][2]["us"].__setitem__(0, float("nan")),
])
def test_invalid_launch_timing_or_order_cannot_vote(damage):
    periods = _fixture(8)
    damage(periods)
    with pytest.raises(ValueError):
        profile_mmq._score(8, periods)


def test_no_input_source_or_device_override():
    with pytest.raises(ValueError, match="unknown MMQ"):
        profile_mmq.generate(b"edited header", 16, "direct-writeback")
    with pytest.raises(ValueError):
        profile_mmq._code(b"not a device image", 8)
    with pytest.raises(ValueError):
        profile_mmq._build(None, None, 32, None)


@pytest.mark.parametrize(("width", "mode", "digest"), [
    (8, "direct-writeback", "21f55081bda37245d923a538648a657b50a050a6b87dc2be068e19ae8f71dc11"),
    (8, "share-first-k", "f6fc4b34350933ddcfd05482bff8a4fbb2f06a28680060aa7220cb42d9ef3079"),
    (16, "direct-writeback", "a48c89b2bd27575177075da17ae8a1820df2def0ffe532245f4095b4374ea2b7"),
    (16, "share-first-k", "aff582922c0ff52d4f655d6b7b6985c9302337169da4da14282ed82f50ab61ef"),
])
def test_generated_specialization_preserves_stream_k_and_math(width, mode, digest):
    source = os.environ.get("IRONMULE_TEST_MODERN_LLAMA_SOURCE")
    if not source:
        pytest.skip("pinned llama.cpp 0.3.38 source not configured")
    path = Path(source) / "ggml" / layout_lab.TARGET
    stock = path.read_bytes()
    candidate = profile_mmq.generate(stock, width, mode)
    assert path.read_bytes() == stock and sha(candidate) == digest
    assert stock.split(b"// kbc == k block continuous")[1] == candidate.split(b"// kbc == k block continuous")[1]
    assert stock.split(b"// Initialize the ids")[0] == candidate.split(b"// Initialize the ids")[0]
    assert b"im_fused && ids_dst != nullptr" in candidate and b"__CUDA_ARCH__ == 860" in candidate
    assert (b"im_routed ? ids_dst + col_low" in candidate) == (mode == "direct-writeback")
    assert (b"blocks_per_ne00.z == 0" in candidate) == (mode == "share-first-k")
    for args in ((8.0, mode), (False, mode), (width, "untrusted")):
        with pytest.raises(ValueError):
            profile_mmq.generate(stock, *args)
