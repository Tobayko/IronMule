"""Read-only, per-lease exposure analysis. The result grants no spending authority.

The account history reports amounts, not a binding limit on adjustments. Keep
the launch-side reserve invariant even if observed charges reconcile exactly.
"""

import re
from datetime import datetime, timezone
from decimal import ROUND_CEILING
from decimal import Decimal as D

from .dream_match import need

MILLIS = 3_600_000
TOLERANCE = D("0.00000001")
FORMATS = ("gpu", "disk", "cpu", "total")
EPOCH = "2026-12-24T00:00:00Z"


def amount(value):
    need(
        type(value) is str
        and re.fullmatch(r"(?:0|[1-9]\d{0,3})(?:\.\d{1,20})?", value, re.ASCII),
        "decimal amount required",
    )
    return D(value)


def integer(value, minimum=0):
    need(type(value) is int and value >= minimum, "integer required")
    return value


def utc(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def verified_bucket(item, first, last, interval, rate):
    need(
        set(item) == {"billed_ms", "start", "stop", "disk_gb", *FORMATS},
        "unknown billing field",
    )
    left = integer(item["start"], 1)
    right = integer(item["stop"], 1)
    available = min(right, last) - max(left, first)
    ms = integer(item["billed_ms"], 1)
    need(
        left % interval == 0
        and right == left + interval
        and 0 < ms <= available * 1000
        and integer(item["disk_gb"]) == 80,
        "outside closed interval",
    )
    gpu, disk, cpu, total = (amount(item[f]) for f in FORMATS)
    need(
        cpu == 0
        and disk > 0
        and gpu > 0
        and abs(gpu + disk - total) < D("1e-12")
        and abs(gpu * MILLIS / ms - rate) < D("0.00001")
        and disk * MILLIS <= D("0.05") * ms
        and total * MILLIS <= D("0.75") * ms,
        "unexpected itemization or hourly rate",
    )
    return ms, gpu, disk, total


def ceiling(seconds):
    return (integer(seconds, 1) * 75 + 3599) // 3600


def lease(record, version, planned):
    need(
        set(record)
        == {
            "version",
            "started",
            "verified",
            "idle",
            "rate",
            "covered",
            "journal",
            "hour",
            "day",
        }
        and integer(record["version"]) == version
        and integer(record["covered"]) == planned,
        "different reservation",
    )
    start, end, idle = (integer(record[k], 1) for k in ("started", "verified", "idle"))
    elapsed = end - start
    rate = amount(record["rate"])
    need(
        rate == D(".69")
        and 0 < elapsed
        and end <= idle <= end + 60
        and elapsed + 60 <= planned,
        "unresolved shutdown or cost",
    )
    rows = {}
    for key, period in (("hour", 3600), ("day", 86400)):
        items = record[key]
        need(type(items) is list and len(items) == 1, "missing or duplicate posting")
        rows[key] = verified_bucket(items[0], start, end, period, rate)
    ms, gpu, disk, total = rows["hour"]
    need(rows["hour"] == rows["day"], "day and hour disagree")
    need(
        record["hour"][0]["start"] // 86400 == record["day"][0]["start"] // 86400,
        "crossed billing day",
    )
    journal = ceiling(elapsed + 60)
    protected = ceiling(planned)
    need(
        amount(record["journal"]) * 100 == journal
        and total * 100 <= journal <= protected,
        "journal mismatch",
    )
    # Use the known 80 GB and even the shortest calendar month. Observed
    # storage time is not necessarily identical to billed compute time.
    month_rate = D(80) * D(".10") / (28 * 24)
    need(
        month_rate <= D(".05") and disk <= month_rate * (elapsed + 60) / 3600,
        "unexpected disk charge",
    )
    return {
        "version": version,
        "seconds_to_verified_stop": elapsed,
        "seconds_to_idle": idle - start,
        "billed_ms": ms,
        "unmatched_wall_ms": elapsed * 1000 - ms,
        "posted_usd": str(total),
        "gpu_usd": str(gpu),
        "storage_usd": str(disk),
        "provisional_cents": journal,
        "retained_cents": protected - journal,
        "protected_cents": protected,
    }


def review(snapshot, balances):
    need(
        set(snapshot)
        == {
            "as_of",
            "historical",
            "prior_hours",
            "prepaid",
            "balance",
            "closed",
            "active",
            "reserved",
            "rows",
            "finality_in_response",
            "launch",
        }
        and integer(snapshot["closed"]) == 46
        and integer(snapshot["active"]) == integer(snapshot["reserved"]) == 0
        and snapshot["prepaid"] is True
        and snapshot["finality_in_response"] is False
        and snapshot["launch"] is False,
        "out-of-scope account state",
    )
    initial = amount(snapshot["historical"])
    need(
        integer(snapshot["prior_hours"]) == 91
        and abs(initial - D("39.520091105632671284")) < TOLERANCE,
        "changed historical postings",
    )
    # The earlier 1.610738 belongs to a different interval and is never
    # credited toward the 44 covered leases.
    old = initial - D("1.6107379514724016")
    old_exposure = 4335 - int(old * 100)
    need(old_exposure == 545, "unresolved earlier leases")
    stamp = snapshot["as_of"]
    need(
        type(stamp) is str
        and re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", stamp
        ),
        "canonical UTC observation required",
    )
    observed = int(datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp())
    need(
        utc(observed) == snapshot["as_of"]
        and type(snapshot["rows"]) is list
        and len(snapshot["rows"]) == 2,
        "invalid snapshot",
    )
    a, b = snapshot["rows"]
    parts = [lease(a, 64, 3600), lease(b, 67, 17400)]
    need(
        utc(a["started"]) >= EPOCH and a["idle"] < b["started"] < b["idle"] < observed,
        "ambiguous intervals",
    )
    need(type(balances) is list and len(balances) == 3, "missing debit bracket")
    opening, middle, current = map(amount, balances)
    need(
        int(opening * 100) == 1036
        and opening > middle > current == amount(snapshot["balance"]),
        "credit mismatch",
    )
    posted = sum(amount(k["posted_usd"]) for k in parts)
    for movement, item in zip((opening - middle, middle - current), parts, strict=True):
        need(
            abs(movement - amount(item["posted_usd"])) < TOLERANCE,
            "movement inconsistent with posting",
        )
    protected = sum(k["protected_cents"] for k in parts)
    estimate = sum(k["provisional_cents"] for k in parts)
    cash = int(current * 100)
    residual = 1036 - protected
    # Protect the ceiling once in the budget. The separate liquidity
    # stress case credits no unconfirmed posting against future exposure.
    stressed = cash - old_exposure - protected - 15
    return {
        "as_of": snapshot["as_of"],
        "prepaid_usd": str(current),
        "continuation": parts,
        "older_covered_cents": 4335,
        "older_cap_cents": 4350,
        "older_provision_cents": old_exposure,
        "continuation_limit_cents": 1036,
        "continuation_coverage_cents": protected,
        "posted_once_usd": str(posted),
        "movement_usd": str(opening - current),
        "free_cap_cents": residual,
        "safety_cents": 15,
        "stress_liquidity_cents": stressed,
        "stress_with_postings_credited_once_cents": stressed + int(posted * 100),
        "if_wall_estimates_bound_cents": cash - old_exposure - estimate - 15,
        "provisional_tail_cents": int(
            (D(estimate) - 100 * posted).to_integral_value(rounding=ROUND_CEILING)
        ),
        "provider_adjustment_limit_cents": None,
        "final_invoice_evidence": False,
        "safe_cents": max(0, min(residual, stressed)),
        "release_cents": 0,
        "current_usd_h": None,
        "new_usd": 0,
        "launch_authorized": False,
    }
