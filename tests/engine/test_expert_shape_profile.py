"""Detect missing idle CTAs, duplicate headers, and disjoint accounting at every J8 width."""

from copy import deepcopy

import pytest

from ironmule import expert_shape_profile as charge


def fixture(n):
    producer = {
        "issued": 39,
        "enabled": 31,
        "lanes": 127,
        "global_input": 8192 * n,
        "global_output": 4096 + 80 * n,
        "shared_read": 32 * n,
        "shared_write": 32 * n,
    }
    prices = tuple(
        {
            "issued": 8 + 2 * i,
            "enabled": 5 + i,
            "lanes": 6 + i,
            "global_input": 512 + 4 * i,
            "global_output": 2048 * i,
            "shared_read": 4 * i,
            "shared_write": 16 * i,
            "front": 8,
            "loop": i,
            "tail": i,
            "outputs": i * 512,
            "mma": 131072 * (int(i > 0) + int(i > 8)),
            "fp32_fma": i * 8,
        }
        for i in range(17)
    )
    return producer, prices


def test_count_the_full_writer_once_for_every_width_and_empty_group():
    for n in range(2, 257):
        writer, prices = fixture(n)
        result = charge.account(
            tuple([n] * 8 + [0] * 248), writer, prices, charge.table(prices)
        )
        slots = 8 * ((n + 7) // 8)
        pair_count = 8 * ((n + 7) // 16)
        idle = n + 256 - slots
        assert result["bands"]["empty"]["groups"] == idle
        assert result["bands"]["9-16"]["groups"] == pair_count
        assert result["combined"]["issued"] == 39 + 8 * (n + 256 - pair_count) + 16 * n
        assert result["combined"]["global_output"] == 4096 + (16384 + 80) * n
        assert result["reader"]["outputs"] == 4096 * n
        assert not result["grant"] and result["hardware_time"] is None


def test_same_shape_digest_is_insufficient_for_invalid_counts():
    writer, prices = fixture(110)
    counts = tuple([110] * 8 + [0] * 248)
    identity = charge.table(prices)
    for i in range(17):
        for key in (
            "loop",
            "outputs",
            "mma",
            "global_output",
            "shared_read",
            "front",
            "enabled",
            "lanes",
        ):
            bad = deepcopy(prices)
            bad[i][key] = (
                True if key == "enabled" else 0 if key == "lanes" else bad[i][key] + 1
            )
            with pytest.raises(ValueError):
                charge.table(bad)
    for key in ("global_input", "global_output", "shared_read", "shared_write"):
        with pytest.raises(ValueError):
            charge.account(counts, writer | {key: writer[key] * 2}, prices, identity)
    other = deepcopy(prices)
    other[0]["global_input"] += 4
    with pytest.raises(ValueError):
        charge.account(counts, writer, other, identity)
