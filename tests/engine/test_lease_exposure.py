"""Financial replays never clear a reserve on the strength of a billing history."""

from copy import deepcopy
from decimal import Decimal as D

import pytest

from lab.portable_gpu import lease_exposure as receipts


def case():
    items = []
    for version, t0, seconds, reserve, fee in (
        (64, 1798243303, 549, 3600, "0.13"),
        (67, 1798247381, 2250, 17400, "0.49"),
    ):
        billed = seconds - 30
        debit = D(".69") * billed / 3600
        data = {
            "version": version,
            "started": t0,
            "verified": t0 + seconds,
            "idle": t0 + seconds + 3,
            "rate": "0.69",
            "covered": reserve,
            "journal": fee,
        }
        for code, period in (("hour", 3600), ("day", 86400)):
            start = t0 // period * period
            data[code] = [
                {
                    "start": start,
                    "stop": start + period,
                    "disk_gb": 80,
                    "billed_ms": billed * 1000,
                    "gpu": format(debit, ".15f"),
                    "cpu": "0",
                    "disk": "0.001",
                    "total": format(debit + D(".001"), ".15f"),
                }
            ]
        items.append(data)
    marks = [D("10.3684")]
    for item in items:
        marks.append(marks[-1] - D(item["hour"][0]["total"]))
    balances = list(map(str, marks))
    return {
        "prepaid": True,
        "as_of": "2026-12-27T09:14:18Z",
        "closed": 46,
        "active": 0,
        "reserved": 0,
        "balance": balances[-1],
        "historical": "39.520091105632671284",
        "prior_hours": 91,
        "rows": items,
        "finality_in_response": False,
        "launch": False,
    }, balances


def test_distinguish_cost_liquidity_and_counterfactuals():
    data, cash = case()
    result = receipts.review(data, cash)
    assert D(result["posted_once_usd"]) == D(cash[0]) - D(cash[-1])
    assert [row["retained_cents"] for row in result["continuation"]] == [62, 314]
    assert result["free_cap_cents"] == 598
    assert result["continuation_coverage_cents"] == 438
    assert (
        result["stress_liquidity_cents"] < 0 < result["if_wall_estimates_bound_cents"]
    )
    assert (
        result["safe_cents"] == result["release_cents"] == 0
        and not result["launch_authorized"]
    )
    assert result["provider_adjustment_limit_cents"] is None
    assert receipts.ceiling(48) == 1 and receipts.ceiling(49) == 2


def test_conflicting_bucket_even_when_grand_total_matches():
    data, cash = case()
    item = data["rows"][0]["day"][0]
    item["gpu"] = str(D(item["gpu"]) - D("0.00000001"))
    item["disk"] = str(D(item["disk"]) + D("0.00000001"))
    with pytest.raises(ValueError, match="day and hour"):
        receipts.review(data, cash)


def test_partial_history_cannot_be_substituted_for_evidence_of_finality():
    data, cash = case()
    for patch in (
        {"finality_in_response": True},
        {"closed": 45},
        {"reserved": 1},
        {"active": False},
        {"prior_hours": 90},
        {"release": True},
        {"balance": "NaN"},
        {"as_of": "2026-12-27T09:14:18"},
        {"launch": True},
    ):
        with pytest.raises(ValueError):
            receipts.review({**data, **patch}, cash)
    for patch in (
        {"verified": data["rows"][0]["idle"] + 1},
        {"hour": []},
        {"rate": "0.71"},
        {"covered": 3000},
        {"hour": data["rows"][0]["hour"] * 2},
        {"journal": "0.12"},
    ):
        changed = deepcopy(data)
        changed["rows"][0].update(patch)
        with pytest.raises(ValueError):
            receipts.review(changed, cash)
    with pytest.raises(ValueError, match="movement"):
        receipts.review(data, [cash[0], str(D(cash[1]) + D("0.001")), cash[2]])
