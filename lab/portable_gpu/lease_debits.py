"""Reconcile prepaid debits with later per-pod postings, without releasing ceilings.

The inputs are a *closed* pair of historical leases. No account access,
budget mutation or permission to launch. Cumulative snapshots are never
summed. Captured ownership and live inventory remain operator checks.
"""

from datetime import datetime
from fractions import Fraction
from math import ceil, floor

from . import lease_exposure as ledger
from .dream_match import need

RATE = 75
WINDOW = 600
ERR = Fraction(1, 100_000_000)
OLD, OLD_CASH, EXTRA, BUFFER = 4335, 545, 1036, 15
MAXIMA = (75, 363)


def money(x):
    return Fraction(ledger.amount(x))


def timestamp(s):
    t = int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())
    need(s == ledger.utc(t), "invalid observation time")
    return t


def partial(record, points, opening, closing, through, bound, *, later_bill=()):
    """Match an earlier debit and its distinct complement to a cumulative bill."""
    first = record["hour"][0]
    milliseconds = first["billed_ms"]
    total = money(first["total"])
    start = record["started"]
    idle = record["idle"]
    need(
        0 < through - idle
        and idle - start + WINDOW < record["covered"]
        and ceil(Fraction(record["covered"] * RATE, 3600)) == bound,
        "unverified lifetime",
    )
    need(
        type(points) is list
        and len(points) >= 4
        and type(opening) is Fraction
        and type(closing) is Fraction
        and opening > closing > 0
        and abs(opening - closing - total) < ERR,
        "debit not attributed",
    )
    changes = []
    prev_time = record["verified"]
    prev_cash = opening
    prev_ms = 0
    prev_post = Fraction(0)
    cumulative = []
    finals = []
    # Once another pod started, the global balance belongs to that
    # bracket. Only the earlier pod's cumulative bill still applies here.
    for i, p in enumerate([*points, *later_bill]):
        need(type(p) is list and len(p) == 4, "unrecognized observation")
        instant = timestamp(p[0])
        cash = money(p[1]) if i < len(points) else prev_cash
        if i >= len(points):
            need(p[1] is None and prev_cash == closing, "different account bracket")
        ms = ledger.integer(p[2])
        post = money(p[3])
        need(
            prev_time < instant <= through
            and closing <= cash <= prev_cash
            and prev_ms <= ms <= milliseconds
            and prev_post <= post <= total
            and (prev_ms == ms) == (prev_post == post)
            and (ms == milliseconds) == (post == total)
            and (ms == 0) == (post == 0)
            and post <= opening - cash + ERR,
            "out of order or extra credit",
        )
        if cash != prev_cash:
            need(instant > prev_time and not post, "unexpected movement")
            changes.append((instant, opening - cash))
        if post > prev_post:
            need(instant > prev_time, "ambiguous posting time")
            change_ms = ms - prev_ms
            need(
                money(record["rate"]) - Fraction(1, 100_000)
                <= (post - prev_post) * 3_600_000 / change_ms
                <= money(record["rate"]) + Fraction(5, 100)
                and (post - prev_post) * 360_000_000 <= RATE * change_ms,
                "uncovered charge increment",
            )
            cumulative.append((instant, ms, post))
        if post == total:
            finals.append(instant)
        prev_time, prev_cash, prev_ms, prev_post = instant, cash, ms, post
    need(
        len(changes) == 2
        and len(finals) >= 2
        and finals[-1] - finals[0] >= 86_400
        and len(cumulative) >= 2
        and cumulative[-1][1:] == (milliseconds, total)
        and prev_cash == closing,
        "unresolved prepaid history",
    )
    match = [v for v in cumulative if abs(v[2] - changes[0][1]) < ERR]
    need(
        len(match) == 1 and changes[1][0] < match[0][0] < finals[0],
        "missing partial witness",
    )
    _, middle_ms, posted = match[0]
    remainder = total - posted
    need(
        0 < middle_ms < milliseconds
        and 0 < posted < total
        and abs(changes[1][1] - changes[0][1] - remainder) < ERR,
        "unconfirmed balance tail",
    )
    # Only independently witnessed whole cents from the earlier partial.
    # No reduction in the authorized total and no credit for the later tail.
    applied = floor(100 * (min(posted, changes[0][1]) - ERR))
    protected = bound - applied
    # Second test without using any settlement of the actual timed service.
    # Allow a *second* complete charge as well as a fresh ten-minute delay.
    # Reject the match if the retained cash cannot absorb both.
    elapsed = ceil(Fraction((idle - start + WINDOW) * RATE, 3600))
    need(
        0 < applied < bound
        and floor(total * 100) >= applied
        and elapsed + ceil(total * 100) <= protected,
        "insufficient independent protection",
    )
    return {
        "version": record["version"],
        "snapshots": len(points),
        "intermediate_billed_ms": middle_ms,
        "final_observed_ms": milliseconds,
        "distinct_postings": len(cumulative),
        "gross_cents": bound,
        "confirmed_prefix_cents": applied,
        "remaining_protection_cents": protected,
        "independent_padded_cents": elapsed,
        "repeat_charge_stress_cents": elapsed + ceil(total * 100),
        "last_to_first_stable_s": finals[-1] - finals[0],
    }


def review(original, cash, observations, intervals):
    old = ledger.review(original, cash)
    need(
        type(observations) is list
        and len(observations) == 2
        and intervals["original_protected_cents"] == old["older_covered_cents"] == OLD
        and intervals["older_cash_cents"] == old["older_provision_cents"] == OLD_CASH
        and intervals["safety_cents"] == old["safety_cents"] == BUFFER
        and intervals["continuation_protected_cents"]
        == old["continuation_coverage_cents"]
        == sum(MAXIMA)
        and intervals["continuation_limit_cents"]
        == old["continuation_limit_cents"]
        == EXTRA
        and intervals["posted_once_usd"] == old["posted_once_usd"]
        and intervals["balance_usd"] == old["prepaid_usd"] == cash[2]
        and intervals["prior_reproduced_cents"] == 4177
        and intervals["prior_separate_dec11_scope_cents"] == 4176
        and intervals["observed_lease_count"] == 46
        and all(
            ledger.integer(intervals[k]) == 0
            for k in ("release_cents", "pods", "pending", "hourly", "safe_cents")
        )
        and intervals["final_invoice_evidence"] is False
        and intervals["launch_authorized"] is False
        and timestamp(intervals["as_of"]) - timestamp(intervals["first_as_of"]) >= 300,
        "different book",
    )
    amounts = list(map(money, cash))
    first, second = observations
    need(
        type(first) is list
        and type(second) is list
        and len(first) == 11
        and len(second) == 128
        and all(type(row) is list and len(row) == 6 for row in second)
        and all(type(row) is list and len(row) == 4 for row in first),
        "missing debit readings",
    )
    anchored = timestamp(second[-1][0])
    records = original["rows"]
    need(
        anchored >= timestamp(intervals["as_of"])
        and timestamp(first[-1][0]) < records[1]["started"] <= timestamp(second[0][0]),
        "missing later check",
    )
    parts = [
        partial(
            records[0],
            first,
            amounts[0],
            amounts[1],
            anchored,
            MAXIMA[0],
            later_bill=[[row[0], None, *row[4:]] for row in second],
        ),
        partial(
            records[1],
            [row[:4] for row in second],
            amounts[1],
            amounts[2],
            anchored,
            MAXIMA[1],
        ),
    ]
    need(
        timestamp(observations[0][0][0]) < records[1]["started"]
        and timestamp(observations[0][1][0]) < records[1]["started"]
        and parts[0]["independent_padded_cents"] + parts[1]["independent_padded_cents"]
        == intervals["continuation_padded_idle_cents"],
        "different idle evidence",
    )
    covered = sum(p["remaining_protection_cents"] for p in parts)
    spent = sum(p["confirmed_prefix_cents"] for p in parts)
    balance = floor(amounts[-1] * 100)
    gross = min(EXTRA, floor(amounts[0] * 100)) - OLD_CASH - sum(MAXIMA) - BUFFER
    prepaid = balance - OLD_CASH - covered - BUFFER
    no_credit_stress = (
        balance
        - OLD_CASH
        - sum(p["repeat_charge_stress_cents"] for p in parts)
        - BUFFER
    )
    original_guard = (
        4350
        - max(
            intervals[k]
            for k in ("prior_reproduced_cents", "prior_separate_dec11_scope_cents")
        )
        - intervals["continuation_padded_idle_cents"]
        - BUFFER
    )
    legacy = old["stress_liquidity_cents"]
    need(
        legacy == intervals["stress_liquidity_cents"] == -14
        and legacy + spent == prepaid
        and spent + covered == sum(MAXIMA),
        "different nominal protection",
    )
    return {
        "schema": "ironmule.prepaid-reconciliation/1",
        "leases": parts,
        "original_cash_stress_cents": legacy,
        "recognized_inside_gross_cents": spent,
        "remaining_protection_cents": covered,
        "gross_retained_cents": spent + covered,
        "historical_cash_retained_cents": OLD_CASH,
        "safety_cents": BUFFER,
        "cash_after_debit_proof_cents": prepaid,
        "full_opening_stress_cents": gross,
        "repeat_without_credit_stress_cents": no_credit_stress,
        "all_lease_interval_limit_cents": original_guard,
        "analytical_limit_cents": max(
            0,
            min(prepaid, gross, no_credit_stress, original_guard, EXTRA - sum(MAXIMA)),
        ),
        "final_invoice": False,
        "ceiling_release_cents": 0,
        "new_usd": 0,
        "reserved": False,
        "launch_authorized": False,
    }
