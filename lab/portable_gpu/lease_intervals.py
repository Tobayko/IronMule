"""Reconcile closed machine time against charged time with exact rational arithmetic.

The caller supplies separately matched ledger and billing rows, including the
original checksums. The padded estimate does not certify invoice finality or
authorize a lease. Neither this module nor Dream can update a reservation.
"""

from fractions import Fraction
from math import ceil, floor

from .lease_exposure import MILLIS, amount, integer, need


def estimate(*, billed_ms, wall_ms, idle_ms, rate_cents, pad_ms, posted, booking):
    """Cover both the full window and postings plus the missing part, once."""
    billed, wall, idle, rate, pad = (
        integer(n, 1) for n in (billed_ms, wall_ms, idle_ms, rate_cents, pad_ms)
    )
    need(billed <= wall <= idle <= wall + 60_000, "ambiguous shutdown")
    need(rate in (64, 75) and pad in (60_000, 600_000), "unknown terms")
    per_ms = Fraction(rate, MILLIS)
    paid, booked = (100 * Fraction(amount(n)) for n in (posted, booking))
    need(0 < paid <= billed * per_ms, "out-of-scope rate")
    need(paid + (wall - billed) * per_ms <= booked, "booking shortfall")
    full = (wall + pad) * per_ms
    remainder = paid + (wall + pad - billed) * per_ms
    need(full >= remainder, "overlapping charges")
    # Keep both the independently confirmed idle time and the earlier
    # confirmation used by the legacy book. Never add their elapsed times.
    return {
        "full_micro": ceil(full * 10_000),
        "posted_plus_micro": ceil(remainder * 10_000),
        "cover_cents": ceil(max(full, remainder)),
        "idle_cover_cents": ceil(max(full, remainder) + (idle - wall) * per_ms),
    }


def independent_total(entries, *, expected, terms, reported):
    """Require the complete ordered population and its external hourly/day sums.

    terms is the independently frozen sequence of (rate, padding). Volumes
    outside the local journal must be separated before calculating both sums.
    """
    required = {
        "ordinal",
        "billed_ms",
        "wall_ms",
        "idle_ms",
        "rate_cents",
        "pad_ms",
        "posted",
        "booking",
        "full_micro",
        "posted_plus_micro",
        "cover_cents",
        "idle_cover_cents",
    }
    need(
        type(entries) is list
        and type(terms) in (tuple, list)
        and len(terms) == len(entries) == integer(expected, 1),
        "incomplete population",
    )
    posted = Fraction()
    verified = idle = unbooked = 0
    for i, (row, (rate, pad)) in enumerate(zip(entries, terms, strict=True), 1):
        need(
            type(row) is dict
            and set(row) == required
            and integer(row["ordinal"]) == i
            and row["rate_cents"] == integer(rate)
            and row["pad_ms"] == integer(pad),
            "different lease or contract",
        )
        checked = estimate(
            **{
                k: row[k]
                for k in (
                    "billed_ms",
                    "wall_ms",
                    "idle_ms",
                    "rate_cents",
                    "pad_ms",
                    "posted",
                    "booking",
                )
            }
        )
        need(
            all(integer(row[k], 1) == v for k, v in checked.items()),
            "inconsistent calculation",
        )
        verified += checked["cover_cents"]
        idle += checked["idle_cover_cents"]
        posted += Fraction(amount(row["posted"]))
        booked = 100 * Fraction(amount(row["booking"]))
        unbooked += max(0, checked["cover_cents"] - floor(booked))
    need(
        type(reported) in (tuple, list)
        and len(reported) == 2
        and all(
            abs(Fraction(amount(x)) - posted) < Fraction(1, 10**8) for x in reported
        ),
        "unmatched billing views",
    )
    return {
        "leases": expected,
        "posted_floor_cents": floor(100 * posted),
        "padded_wall_cents": verified,
        "padded_idle_cents": idle,
        "extra_over_booked_cents": unbooked,
        "final_invoice_evidence": False,
        "release_cents": 0,
        "launch_authorized": False,
    }
