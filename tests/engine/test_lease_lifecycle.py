"""Never convert an uncorroborated prepaid movement to free project budget."""

import pytest

from lab.portable_gpu import lease_lifecycle as ledger


def observation():
    charge = "0.0041066501289606094"
    row = {
        "v": "v287",
        "lease_s": 89,
        "create_us": 1000000,
        "delete_us": 22000000,
        "dt_us": 21000000,
        "reported_us": 21426000,
        "gpu_usd": charge,
        "disk_usd": "0",
        "cpu_usd": "0",
        "total_usd": charge,
        "gb": 80,
        "price": "0.69",
    }
    item = {"study": "v287", "wall_s": 89, "time_ms": 21426, "amount_usd": charge}
    return row, item, "v287", 89, 96


def test_receipt_holds_whole_idle_lifetime_pad_and_duplicate_charge():
    # 96+600 seconds at the full cap, then pay the reported amount again.
    assert ledger._metered(*observation()) == (15, 16)


def test_wrong_bucket_rate_resource_or_unbooked_storage_cannot_blend_in():
    for index, key, value in [
        (0, "create_us", 2000000),
        (0, "delete_us", 22000001),
        (0, "lease_s", 88),
        (0, "reported_us", 22426000),
        (0, "gb", 81),
        (0, "cpu_usd", "0.001"),
        (0, "price", "0.70"),
        (0, "disk_usd", "0.0002"),
        (1, "study", "v67"),
        (1, "time_ms", 21425),
        (1, "amount_usd", "0.0041"),
    ]:
        args = observation()
        args[index][key] = value
        with pytest.raises(ValueError):
            ledger._metered(*args)
    args = observation()
    # Both times agree with each other, outside the provider precision.
    args[0].update(dt_us=20000000, delete_us=21000000)
    with pytest.raises(ValueError, match="unmatched lifetime"):
        ledger._metered(*args)


def test_duplicate_or_reordered_lifecycle_observations_do_not_corroborate():
    first = {
        "as_of": "2026-12-27T12:00:00Z",
        "lifetimes": [1, 2, 3],
        "launch": False,
        "release_cents": 0,
    }
    second = dict(first, as_of="2026-12-27T12:05:00Z")
    assert ledger._events([first, second]) == first["lifetimes"]
    for change in (
        {"as_of": "2026-12-27T12:04:59Z"},
        {"launch": True},
        {"lifetimes": [2, 1, 3]},
        {"release_cents": 1},
        {"release_cents": False},
    ):
        with pytest.raises(ValueError):
            ledger._events([first, {**second, **change}])
