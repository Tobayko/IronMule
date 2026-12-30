"""Audit refusal evidence, recipe identity, path decisions and numerical work."""

from ironmule._experience_store import encode, sha

from . import dream_packets569_frontier as progress
from . import dream_packets570_counters as counters
from . import dream_packets570_screen as screen
from . import dream_study_cost as timings
from .dream_match import need
from .dream_pairs494_counters import get, same

ROOT = "d0ace42a3604b5f2dd9191511ecea7e067ab206b"


def cost(raw):
    return timings.verified_cost(raw, "570", 674, 27)


def guard(raw):
    parent = get(raw, "lesson552")
    restored = get(raw, "restored553")
    origin = get(raw, "root553")
    account = get(raw, "account562")
    need(
        sha(encode(parent)) == restored["lesson"] == origin["tip"]
        and parent["trial"] == sha(raw["report552.json"])
        and restored["identity"]
        and restored["entries"] == 395
        and parent["next"] == restored["next"] == "pause"
        and not restored["launch"]
        and not origin["device"]
        and parent["required"] == "reduce_repeated_single_path_work"
        and not account["launch"]
        and account["release_cents"] == 0
        and len(account["sweeps"]) == 2
        and all(
            r["verified_shutdown"] and not r["launch"] and r["release_cents"] == 0
            for r in account["sweeps"]
        ),
        "unverified lineage or account",
    )
    retained = get(raw, "retained570")
    same(sorted(retained), ["pre554.err", "probe564.err"])
    need(
        all(sha(raw[k]) == v[1] and v[1] != v[0] for k, v in retained.items())
        and b"wrong code extent" in raw["pre554.err"]
        and b"unknown expert address" in raw["probe564.err"]
        and b"Failed: DID NOT RAISE" in raw["suite569.log"]
        and b"3 passed" in raw["strict569.log"]
        and b"1 failed" in raw["suite560.log"]
        and b"2 passed" in raw["again560.log"]
        and sha(raw["account562.json"])
        == "0570483aadba90e09271231448fd545d96569e58168cbb32e993fe7eaf01fd5d"
        and get(raw, "before565")["pins"]["probe564.err"]
        == retained["probe564.err"][0],
        "missing stopped attempt",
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


def pack(raw):
    guard(raw)
    workers = cost(raw)
    outcome = screen.screens(raw, workers)
    coverage, mutants, view = counters.replay(raw)
    decisions = progress.replay(raw)
    abuse = get(raw, "abuse569")
    need(
        sha(encode(decisions)) == abuse["work"]
        and sum(abuse["counts"].values()) == 382
        and not abuse["grant"]
        and not abuse["device"],
        "changed response controls",
    )
    artificial = decisions["artificial"]
    diagnostic = {
        k: decisions[k]
        for k in (
            "calibration",
            "artificial",
            "gross_margin",
            "coefficients",
            "synthetic_writer",
            "same_archive",
        )
    }
    need(
        sum(row["cases"] for row in artificial.values()) == 1275
        and sum(row["frequency"]["tradeoff"] for row in artificial.values()) == 286,
        "missing counterexamples",
    )
    next_move = "verify_writer_and_reader_on_new_and_concentrated_routes"
    return {
        "source_tree": ROOT,
        "predecessor": sha(raw["report552.json"]),
        "previous_goal": get(raw, "lesson552")["required"],
        "compiler": "CUDA 12.8 / sm_86, offline",
        "reader": "Q4_K J8 K2048, gate/up before GLU",
        "target": "bounded_copy_dependency_intervention",
        "workers": workers,
        "coverage": coverage,
        "mutations": mutants,
        "images": 192,
        "observations": 208,
        "decision": outcome,
        "binding": get(raw, "decision565"),
        "diagnosis": diagnostic,
        "comparisons": view["comparisons"],
        "vetoes": get(raw, "matched562")["veto"],
        "number_eligible": len(get(raw, "matched562")["eligible"]),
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
