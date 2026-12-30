"""Audit refusal evidence, recipe identity, path decisions and numerical work."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_frontier590_counters as counters
from . import dream_frontier590_routing as routing
from . import dream_frontier590_screen as screen
from .dream_frontier590_cost import cost
from .dream_match import need
from .dream_pairs494_counters import get, same

ROOT = "85ed96d394f2f4037182a71ba4b3b507215bf550"


def guard(raw):
    parent = get(raw, "lesson570")
    restored = get(raw, "restored571")
    origin = get(raw, "base571")
    account = get(raw, "account562")
    need(
        sha(encode(parent)) == restored["lesson"] == origin["lesson"]
        and parent["trial"] == sha(raw["report570.json"])
        and restored["identity"]
        and restored["entries"] == 397
        and parent["next"] == restored["next"] == "pause"
        and not restored["launch"]
        and origin["tree"] == ROOT
        and origin["prior"] == sha(raw["report570.json"])
        and parent["required"]
        == "verify_writer_and_reader_on_new_and_concentrated_routes"
        and not account["launch"]
        and account["release_cents"] == 0
        and len(account["sweeps"]) == 2
        and all(
            r["verified_shutdown"] and not r["launch"] and r["release_cents"] == 0
            for r in account["sweeps"]
        ),
        "unverified lineage or account",
    )
    retained = get(raw, "retained590")
    same(
        sorted(retained),
        ["build574.err", "dry584.err", "slice584.err", "verify588.err"],
    )
    need(
        all(sha(raw[k]) == v[1] and v[1] != v[0] for k, v in retained.items())
        and b"unknown expert address" in raw["slice584.err"]
        and b"SyntaxError" in raw["dry584.err"]
        and b"AssertionError" in raw["verify588.err"]
        and sha(raw["account562.json"])
        == "0570483aadba90e09271231448fd545d96569e58168cbb32e993fe7eaf01fd5d",
        "omitted evidence",
    )
    for record in account["sweeps"]:
        cost = record["account"]
        need(
            cost["closed"] == 48
            and cost["current_usd_h"]
            == cost["pending"]
            == cost["local_pending"]
            == cost["pods"]
            == 0
            and not cost["launch_authorized"]
            and not cost["final_invoice"]
            and cost["cash_if_reserve_paid_twice_cents"] == -1
            # The full receipt is pinned above. Require the two readings to agree.
            and cost["balance_usd"] == account["sweeps"][0]["account"]["balance_usd"],
            "unverified budget state",
        )


def overlap(raw):
    """Count exact repeat opportunities, keeping the stress cases separate.

    Private input comparison has already happened. Reconcile the aggregate
    opportunity bound with the complete captured inventory, never reuse data.
    """
    totals = {}
    for title, source in (("expanded", "maps571"), ("archive", "maps481")):
        record = get(raw, "incidence589-" + title)
        sizes = [
            sum(row) // 8
            for g in get(raw, source)
            for block in g["blocks"]
            for row in block
        ]
        need(
            len(record["rows"]) == len(sizes)
            and not any(record[k] for k in ("service", "device", "grant")),
            "missing duplicate survey",
        )
        combined = Counter()
        for i, (n, r) in enumerate(zip(sizes, record["rows"], strict=True)):
            duplicates = 15 * n // 16 if title == "expanded" and i >= 150 else 0
            same(
                r,
                {
                    "n": n,
                    "same_float": duplicates,
                    "same_packed": duplicates,
                    "pairs_before": duplicates * 8,
                    "pairs_after": duplicates * 8,
                    "route_float": duplicates,
                    "route_packed": duplicates,
                },
            )
            combined.update(r)
        same(dict(combined), record["summary"])
        totals[title] = dict(combined)
    return totals


def diagnose(view):
    results = {}
    for title, items in zip(("original", "expanded"), view["panels"], strict=True):
        below = equal = former = 0
        for row in items:
            totals = row["totals"]
            proposal = totals["v583"]
            for prior in ("v531", "v552", "v570"):
                base = totals[prior]
                need(
                    proposal["issued"] <= base["issued"]
                    and proposal["global_input"] <= base["global_input"]
                    and (prior == "v570" or proposal["issued"] < base["issued"]),
                    "cost regression",
                )
            change = proposal["issued"] - totals["v570"]["issued"]
            need(
                change == -3072 * row["groups"]
                and proposal["global_input"] == totals["v570"]["global_input"],
                "changed per-pair estimate",
            )
            below += change < 0
            equal += change == 0
            former += totals["v570"]["issued"] > totals["v531"]["issued"]
        results[title] = {
            "rows": len(items),
            "less": below,
            "equal": equal,
            "previous_deficits": former,
        }
    same(
        results,
        {
            "original": {"rows": 87, "less": 82, "equal": 5, "previous_deficits": 0},
            "expanded": {"rows": 159, "less": 95, "equal": 64, "previous_deficits": 10},
        },
    )
    return results


def pack(raw):
    guard(raw)
    workers = cost(raw)
    capture, writer, forecast = routing.verify(raw)
    outcome = screen.screens(raw, workers)
    coverage, mutants, view = counters.replay(raw)
    diagnosis = diagnose(view)
    next_move = "verify_all_live_columns_on_expanded_routes"
    return {
        "source_tree": ROOT,
        "predecessor": sha(raw["report570.json"]),
        "previous_goal": get(raw, "lesson570")["required"],
        "compiler": "CUDA 12.8 / sm_86, offline",
        "reader": "Q4_K J8 K2048, gate/up before GLU",
        "target": "remove_paired_address_work_without_extra_first_load_dependency",
        "workers": workers,
        "coverage": coverage,
        "mutations": mutants,
        "capture": capture,
        "producer": writer,
        "prior_forecast": forecast["forecast"],
        "images": 104,
        "observations": 112,
        "decision": outcome,
        "binding": get(raw, "decision585"),
        "diagnosis": diagnosis,
        "projection_bound": view["bound"],
        "panels": {title: view[title] for title in diagnosis},
        "identical_inputs": overlap(raw),
        "vetoes": get(raw, "matched582")["veto"],
        "number_eligible": len(get(raw, "matched582")["eligible"]),
        "service": False,
        "grant": False,
        "g2": False,
        "next_experiment": next_move,
        "new_gpu_actions": 0,
        "usd": 0,
        "learning_advantage": False,
        "hardware_transfer": False,
        "adopt": False,
        "cause_confirmed": False,
        "device_execution": False,
        "ttft": None,
        "tokens_per_second": None,
        "vllm": None,
    }
