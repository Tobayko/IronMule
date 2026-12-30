"""Bind two offline optimizations, their controls and the learning comparison."""

from ironmule._experience_store import encode, sha

from . import dream_lanes512_counters as consumer
from . import dream_lanes512_routing as routing
from . import dream_lanes512_screen as screens
from .dream_match import need
from .dream_pairs494_counters import get, same

ROOT = "1e2287354a7f2977a57df61ca6d004718e3f9519"


def guard(raw):
    root = get(raw, "root495")
    initial = get(raw, "lesson494")
    earlier = get(raw, "report494")
    need(
        root["tip"] == sha(encode(initial))
        and initial["trial"] == sha(raw["report494.json"])
        and earlier["counter_source"] == sha(raw["census493.json"])
        and earlier["model_scope"] == "four_block_cpu_capture"
        and earlier["next_experiment"]
        == "reuse_repeated_scale_conversions_with_same_outputs_and_no_extra_barriers"
        and not earlier["device_execution"]
        and not root["device"]
        and not earlier["g2"],
        "unexpected source",
    )
    same(get(raw, "activity478")["pair55"], initial["report"]["historical_55"])
    need(
        get(raw, "restored495")["lesson"] == root["tip"]
        and get(raw, "restored495")["entries"] == 389,
        "invalid predecessor",
    )
    account = get(raw, "account474")
    need(
        not account["launch"]
        and account["release_cents"] == 0
        and len(account["sweeps"]) == 2
        and all(
            row["verified_shutdown"] and row["release_cents"] == 0 and not row["launch"]
            for row in account["sweeps"]
        ),
        "cost evidence",
    )
    failures = get(raw, "retained512")
    need(
        set(failures)
        == {
            "build495.err",
            "review497.err",
            "fault499.err",
            "post500.err",
            "post503.err",
        }
        and all(sha(raw[k]) == v[1] and v[1] != v[0] for k, v in failures.items()),
        "missing failed diagnostics",
    )
    need(
        b"wrong reader" in raw["post500.err"]
        and b"plain rejected duplicate-store" in raw["early508.log"]
        and b"tagged rejected layout" in raw["early508.log"]
        and b"AssertionError" in raw["fault499.err"],
        "lost negative outcome",
    )
    return initial


def verify_negatives(raw):
    old = get(raw, "evidence507")
    probe = get(raw, "mutate511")
    mutants = {k: slot["entries"] for k, slot in probe["rejected"].items()}
    balanced = [
        x
        for results in mutants.values()
        for k, x in results.items()
        if k.startswith("balanced")
    ]
    need(
        all(len(x) == 50 for x in mutants.values())
        and len(balanced) == 8
        and all("individual activity" in x["failure"] for x in balanced)
        and not probe["grant"]
        and not probe["device"],
        "missing balanced counter challenge",
    )
    return {
        "reader_records": sum(old["negative"].values()),
        "missing_cases": old["missing"],
        "producer_workers": get(raw, "audit510")["negative"],
        "producer_balanced": len(balanced),
        "producer_total": sum(map(len, mutants.values())),
        "combinations": len(get(raw, "audit511")["negative"]),
    }


def pack(raw):
    initial = guard(raw)
    work = screens.workers(raw)
    learned = screens.learn(raw, work)
    complete = screens.complete(raw, work)
    controls = screens.interventions(raw)
    coverage = consumer.replay(raw)
    rows, summary = routing.replay(raw)
    selected = summary["work"]
    primary = selected["control_vs_mixed"]["primary"]
    new = selected["single_vs_mixed"]["primary"]
    need(
        primary["total"]["instruction_advantage"]
        and not new["total"]["instruction_advantage"]
        and primary["producer"]["delta"]["issued"] > 0
        and new["total"]["delta"]["global_input"] < 0,
        "unbound tradeoff",
    )
    return {
        "source_tree": ROOT,
        "predecessor": sha(raw["report494.json"]),
        "previous_goal": initial["required"],
        "compiler": "CUDA 12.8 / sm_86, offline",
        "reader": "Q4_K J8 K2048, gate/up before GLU",
        "target": "share_selected_scale_extractions_by_warp_shuffle",
        "admitted": "mixed_ec_vs_sgc_for_isolated_validation_only",
        "workers": work,
        "screen": learned,
        "images": complete,
        "controls": controls,
        "negative": verify_negatives(raw),
        "coverage": coverage,
        "comparisons": selected,
        "scenario": {
            "occurrences": len(rows),
            "ordered": len({v["ids"] for v in rows}),
            "histograms": len({v["map"] for v in rows}),
            "paired": sum(v["groups"] for v in rows),
            "synthetic": get(raw, "audit510")["result"]["panels"],
            "blocks": sum(
                get(raw, "audit" + k)["result"]["blocks"] for k in ("510", "511")
            ),
        },
        "tradeoff": "fewer_requested_input_bytes_but_more_instructions_than_optimized_single",
        "next_experiment": "estimate_transfer_regret_before_accepting_a_learned_prior",
        "scope_limit": "no_dramspeed_cache_latency_or_register_occupancy_measurement",
        "hardware_transfer": False,
        "service": False,
        "device_execution": False,
        "cause_confirmed": False,
        "g2": False,
        "adopt": False,
        "new_gpu_actions": 0,
        "usd": 0,
        "training_labels": 0,
        "learning_advantage": False,
        "ttft": None,
        "tokens_per_second": None,
        "vllm": None,
    }
