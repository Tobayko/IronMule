"""Audit only. Bind metered time to provider lifecycle events, never to a price estimate.

No API, no authorization, no change to cumulative bookings. The operator
independently binds per-resource identifiers and live inventories. This
replay uses aggregate receipts only and never exports account identifiers.
"""

from fractions import Fraction
from math import ceil, floor

from ironmule._experience_store import encode, sha

from . import lease_debits as old
from .dream_match import need

number, timestamp = old.money, old.timestamp
integer = old.ledger.integer
BOOK = "178b0e606b795a769190fcab7f7fd2b116d2271069f183c27b076d6ec9d95cd8"
PROOF = "783760abc436e1dcaacc3f976e7338ceeb2d3b38386b0009ade753a0f1b403cf"
INVENTORY = "c02f73527088bb7efa811d544b15f128aab0420d0a440aed5f9081139b346634"
EVENTS = "3e8b277ff723f6d911c56722fd817e5c5b379797de2cf8f0f38241ca78097965"
SECOND = 1_000_000
HOUR = 3600 * SECOND


def _metered(row, item, version, wall, idle):
    """Match exact pod lifetime. The audit feed truncates to whole seconds."""
    create, end, size, charged = (
        integer(row[k], 1) for k in ("create_us", "delete_us", "dt_us", "reported_us")
    )
    need(
        row["v"] == item["study"] == version
        and integer(row["lease_s"]) == integer(item["wall_s"]) == wall
        and 0 < create < end
        and end + SECOND <= wall * SECOND
        and create % SECOND == end % SECOND == 0
        and end - create == size
        and abs(size - charged) < SECOND
        and charged == integer(item["time_ms"], 1) * 1000
        and wall < idle <= wall + 60,
        "unmatched lifetime",
    )
    gpu, disk, cpu, total, price = (
        number(row[k]) for k in ("gpu_usd", "disk_usd", "cpu_usd", "total_usd", "price")
    )
    need(
        integer(row["gb"]) == 80
        and cpu == 0
        and price == Fraction(69, 100)
        and abs(gpu * HOUR / charged - price) < Fraction(1, 100_000)
        and 0 <= disk <= Fraction(8 * (wall + 60), 28 * 24 * 3600)
        and 0 < total == number(item["amount_usd"])
        and abs(gpu + disk - total) < Fraction(1, 10**12)
        and total * HOUR * 100 <= charged * old.RATE,
        "inconsistent price",
    )
    padded = ceil(Fraction((idle + old.WINDOW) * old.RATE, 3600))
    return padded, padded + ceil(total * 100)


def _events(observations):
    need(type(observations) is list and len(observations) == 2, "missing event pair")
    first, second = observations
    for sample in observations:
        need(
            set(sample) == {"as_of", "launch", "release_cents", "lifetimes"}
            and sample["launch"] is False
            and integer(sample["release_cents"]) == 0
            and len(sample["lifetimes"]) == 3,
            "invalid event observation",
        )
    need(
        timestamp(second["as_of"]) - timestamp(first["as_of"]) >= 300
        and encode(first["lifetimes"]) == encode(second["lifetimes"]),
        "event disagreement",
    )
    return first["lifetimes"]


def _sweep(row):
    account = row["account"]
    start, finish = timestamp(row["start"]), timestamp(row["finish"])
    need(
        start <= timestamp(account["as_of_utc"]) <= finish <= start + 136
        and row["mode"] == "PREPAID"
        and row["prepaid_aligned"]
        is row["verified_shutdown"]
        is row["queue_clear"]
        is True
        and account["reported_included"] is True
        and row["external_confirmation_of_final_charge"]
        is account["final_invoice"]
        is False
        and account["reservation_active"]
        is account["launch_authorized"]
        is row["launch"]
        is False
        and all(
            integer(account[k]) == 0
            for k in (
                "pods",
                "pending",
                "local_pending",
                "current_usd_h",
                "release_cents",
                "safe_cents",
            )
        )
        and integer(row["release_cents"]) == 0
        and integer(account["closed"]) == 47
        and integer(row["independent_idle_s"]) == 96,
        "unsettled inventory",
    )
    clean = {k: v for k, v in row.items() if k not in ("start", "finish")}
    clean["account"] = {k: v for k, v in account.items() if k != "as_of_utc"}
    return sha(encode(clean))


def review(book, sweeps, observations):
    need(sha(encode(book) + b"\n") == BOOK, "changed earlier book")
    proof = old.review(**book)
    need(
        sha(encode(proof) + b"\n") == PROOF
        and proof["analytical_limit_cents"] == 33
        and proof["remaining_protection_cents"] == 391
        and proof["gross_retained_cents"] == 438
        and type(sweeps) is list
        and len(sweeps) == 2,
        "unsupported historical exposure",
    )
    left, right = sweeps
    need(
        timestamp(right["start"]) - timestamp(left["finish"]) >= 300
        and _sweep(left) == _sweep(right) == INVENTORY,
        "unstable accounting",
    )
    events = _events(observations)
    need(
        timestamp(left["finish"]) <= timestamp(observations[0]["as_of"])
        and timestamp(observations[1]["as_of"]) >= timestamp(right["finish"]),
        "unwitnessed events",
    )
    account = right["account"]
    postings = right["latest"]
    bounds = [
        _metered(row, item, *spec)
        for row, item, spec in zip(
            events,
            postings,
            (("v64", 549, 556), ("v67", 2250, 2256), ("v287", 89, 96)),
            strict=True,
        )
    ]
    need(
        sha(encode(events)) == EVENTS
        and [x["repeat_charge_stress_cents"] for x in proof["leases"]]
        == [bounds[0][1], bounds[1][1]]
        and bounds[-1] == (15, 16),
        "unexpected liability",
    )
    paid = sum(number(x["amount_usd"]) for x in postings)
    opening = number(book["cash"][0])
    current = number(account["balance_usd"])
    earlier = number(book["intervals"]["pre_continuation_posted_usd"])
    need(
        abs(opening - current - paid) < old.ERR
        and abs(number(book["cash"][-1]) - current - number(account["reported_usd"]))
        < old.ERR
        and all(
            abs(earlier + paid - number(right["rollup"][k]["amount_usd"])) < old.ERR
            for k in ("day", "hour")
        ),
        "unexplained debit",
    )
    # The 30-cent booking remains counted in both cumulative ceilings. Only
    # liquidity can use the independently closed and metered time envelope.
    last = bounds[-1][1]
    cash = floor(current * 100)
    limits = {
        "previous": proof["analytical_limit_cents"] - last,
        "prepaid": cash - 545 - 391 - 15 - last,
        "opening": min(floor(opening * 100), 1036) - 545 - 438 - 15 - last,
        "duplicate": cash - 545 - sum(check for _, check in bounds) - 15,
        "independent": 4350 - 4177 - sum(p for p, _ in bounds[:2]) - 30 - 15,
        "nominal": 1036 - 438 - 30,
    }
    limit = max(0, min(limits.values()))
    return {
        "schema": "ironmule.lifecycle/1",
        "bounds_cents": limits,
        "analytical_limit_cents": limit,
        "maximum_work_s": max(0, limit * 3600 // old.RATE - old.WINDOW),
        "initial_history_cents": 4335,
        "continuation_covered_cents": 468,
        "protected_cash_cents": 545 + 391 + last,
        "closed_287_cash_cents": last,
        "safety_cents": 15,
        "final_invoice": False,
        "release_cents": 0,
        "new_usd": 0,
        "launch_authorized": False,
    }
