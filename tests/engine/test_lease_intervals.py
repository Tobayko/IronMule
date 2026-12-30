"""A historical exposure replay cannot clear a hold or hide a missing resource."""

import pytest

from lab.portable_gpu import lease_intervals as book


def entry(ordinal=1):
    raw = {
        "billed_ms": 500_000,
        "wall_ms": 549_000,
        "idle_ms": 556_000,
        "rate_cents": 75,
        "pad_ms": 600_000,
        "posted": "0.1",
        "booking": "0.13",
    }
    return {"ordinal": ordinal, **raw, **book.estimate(**raw)}


def test_clock_starts_at_reservation_and_ends_at_later_idle_confirmation():
    row = entry()
    assert row["full_micro"] == 239375 and row["posted_plus_micro"] == 235209
    assert row["cover_cents"] == 24 and row["idle_cover_cents"] == 25
    # Paid time is already contained within this independently held interval.
    out = book.independent_total(
        [row], expected=1, terms=[(75, 600_000)], reported=["0.1", "0.1"]
    )
    assert out["posted_floor_cents"] == 10 and out["extra_over_booked_cents"] == 11
    assert out["padded_idle_cents"] == 25 and out["release_cents"] == 0
    assert not out["launch_authorized"] and not out["final_invoice_evidence"]


def test_per_lease_rounding_and_population_integrity():
    sample = [entry(), entry(2)]

    def total(rows, day="0.2"):
        return book.independent_total(
            rows, expected=2, terms=[(75, 600_000)] * 2, reported=["0.2", day]
        )

    assert total(sample)["padded_idle_cents"] == 50
    for rows in (sample[:1], sample[::-1], [entry(), entry()], sample + [entry(3)]):
        with pytest.raises(ValueError):
            total(rows)
    with pytest.raises(ValueError):
        total(sample, "0.20000001")
    for patch in (
        {"posted": "0.105"},
        {"booking": "0.11"},
        {"billed_ms": True},
        {"pad_ms": 60_000},
        {"idle_ms": 548_999},
        {"idle_ms": 609_001},
        {"rate_cents": 64},
        {"wall_ms": 499_999},
        {"cover_cents": 23},
        {"posted_plus_micro": 235208},
        {"allow": True},
        {"posted": "NaN"},
    ):
        with pytest.raises(ValueError):
            total([{**entry(), **patch}, entry(2)])


def test_one_millisecond_over_whole_cent_rounds_up():
    def calc(ms):
        return book.estimate(
            billed_ms=ms,
            wall_ms=ms,
            idle_ms=ms,
            rate_cents=75,
            pad_ms=60_000,
            posted="0.01",
            booking="0.02",
        )

    assert calc(84_000)["cover_cents"] == 3
    assert calc(84_001)["cover_cents"] == 4
