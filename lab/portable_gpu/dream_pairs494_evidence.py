"""Bind source forecasts to physical counter errors and isolate new questions."""

import json

from ironmule import expert_pressure as pressure
from ironmule._experience_store import encode, sha

from . import dream_pairs478_profile as profile
from . import dream_pairs479_probe as probe
from . import dream_pairs480_forecast as forecast
from . import dream_pairs481_analysis as analysis
from . import dream_pairs481_verify as capture
from . import dream_pairs494_audit as audit
from . import dream_pairs494_counters as trace
from .dream_match import need
from .dream_pairs494_counters import get, same


def historical(raw):
    clock = get(raw, "activity478")
    windows = clock["windows"]
    old = json.loads(raw["profile189.json"])
    need(
        len(windows) == 76
        and len({(w["label"], w["index"]) for w in windows}) == len(windows),
        "lost scope",
    )
    for record, source in zip(windows, old, strict=True):
        same(
            [record[k] for k in ("label", "index", "width", "span_ns", "events")],
            [source[k] for k in ("label", "index", "width", "span_ns", "events")],
        )
        need(
            all(type(v) is int and v >= 0 for v in record["ns"].values())
            and sum(record["ns"].values()) == record["span_ns"]
            and record["ns"]["q4_j" + str(record["tile"])]
            == sum(t[2] for t in source["roles"]["q4"]),
            "different profile",
        )
    group = profile.combine([w for w in windows if w["width"] == 110])
    total = profile.combine(windows)
    same(total, clock["all"])
    same(group, clock["pair55"])
    same(group["scenario_removed"], [178307176, 588798118])
    need(
        group["markers"] == 12
        and not clock["device_routing_available"]
        and clock["service_time"] is None,
        "extrapolated timing",
    )
    return {
        "pair55": group,
        "historical_markers": len(windows),
        "all": total,
        "source": clock["source"],
        "timing": "marked_prefill_windows",
        "ttft": None,
        "estimated_speedup": None,
        "live_identities": False,
    }


def matches(raw):
    first = get(raw, "fit479")
    held = get(raw, "panel479")
    transfer = probe.check(raw, first, held)
    same(transfer, get(raw, "transfer479"))
    runs = get(raw, "groups481")
    replay, ordered = capture.inspect(
        runs, raw["source481.json"], get(raw, "prepare481")["source"]
    )
    same(replay, get(raw, "accepted481"))
    need(
        len(ordered) == replay["layers"] == 87
        and replay["groups"] == 22
        and replay["outputs"] == 222,
        "missing capture",
    )
    cases = get(raw, "maps481")
    report = analysis.compare(cases, runs[0]["doc"]["records"])
    same(report, get(raw, "outcome481"))
    need(
        get(raw, "decision478")["next"] == "pause"
        and first["decision"] == "evaluate_offline"
        and not transfer["all_shapes"]
        and not transfer["missed"]
        and not report["approved"]
        and not report["g2"],
        "unexpected change",
    )
    for attempt in report["controls"].values():
        for key in ("separate", "slot_swap"):
            same(attempt[key]["exact_tokens"], [True, True])
            same(attempt[key]["exact_vectors"], [key == "slot_swap"] * 2)
    return {
        "original_choice": get(raw, "decision478")["choice"],
        "intervention": first["hypothesis"],
        "predeclared_failure": first["baseline_miss"],
        "discovery": {
            k: first["discovery"][k]
            for k in ("unique", "original", "saved", "losses_or_ties")
        },
        "archived55": transfer["by_case"]["0"],
        "other_archived_misses": transfer["maps"]["losses_or_ties"],
        "cpu": replay,
        "unmatched_joins": len(report["hypothetical_join"]),
        "controls": report["controls"],
        "source_forecast": report["primary"]["totals"],
        "device_verified": False,
    }


def calibrate(projected, maps, image):
    panel = []
    flat = [tuple(h) for v in maps for block in v["blocks"] for h in block]
    for matrix, counts in zip(projected["matrices"], flat, strict=True):
        before = forecast.predict(counts)["traffic"]
        parent = matrix["parent"]
        new = matrix["candidate"]
        delta = {k: new[k] - parent[k] for k in ("global_input", "issued", "enabled")}
        metadata = parent["global_input"] - before["base"]
        need(
            delta["global_input"] == before["tg"] - before["base"] and metadata < 0,
            "forecast changed",
        )
        panel.append(
            {
                "id": matrix["map"],
                "widths": matrix["widths"],
                "input": delta["global_input"],
                "metadata": metadata,
                "issued": delta["issued"],
                "enabled": delta["enabled"],
            }
        )
    learned = pressure.calibrate(panel[:66], image=image, split=9)
    seen = {row["id"] for row in panel[:66]}
    probes = panel[66:]
    same_ids = 0
    for row in probes:
        same_ids += row["id"] in seen
        if learned["usable_offline"]:
            q = pressure.estimate(row["widths"], learned, image=image)
            same(q, {k: row[k] for k in q})
    return {
        "learned": learned,
        "additional": len(probes),
        "repeated": same_ids,
        "distinct_total": len({r["id"] for r in panel}),
        "scope": "retrospective_same_binary_and_width_table",
        "primary_bias": sum(row["metadata"] for row in panel[:9]),
    }


def costs(raw, matrix):
    actual = matrix["metrics"]
    need(
        not matrix["hardware"]
        and not matrix["timing"]
        and not matrix["producer_included"]
        and not matrix["adopt"]
        and matrix["source_matches"] == 87
        and actual["all"]["outcomes"]["issued"]["more"] == 87
        and not any(g["instruction_advantage"] or g["adopt"] for g in actual.values()),
        "unearned credit",
    )
    data = get(raw, "evidence493")
    need(
        data["profile"] == sha(encode(matrix))
        and data["coverage"]["actual"] == 1114112
        and data["coverage"]["synthetic"] == 630784
        and sum(data["negative"].values()) == 343
        and data["missing"] == 20,
        "missing coverage",
    )
    proof = get(raw, "final491")
    learned = calibrate(
        matrix, get(raw, "maps481"), proof["receipts"]["reader"]["code"]
    )
    need(
        learned["learned"]["usable_offline"]
        and learned["distinct_total"] == 78
        and learned["repeated"] == 9,
        "forecast did not survive replay",
    )
    classes = {}
    for width in matrix["widths"]:
        w = width["width"]
        common = width["trial"]["reduction"]
        before = width["parent"]["reduction"]
        if w:
            blocks = 16 if w > 8 else 8
            need(
                common["Extract"] == before["Extract"] == 4096 * blocks
                and common["Fused"] == before["Fused"] == 4096 * blocks,
                "changed conversion count",
            )
        classes[str(w)] = {
            k: width["difference"]["summary"].get(k, 0)
            for k in ("issued", "enabled", "loop", "front", "tail")
        }
    return {
        "summary": actual,
        "calibration": learned,
        "coverage": data["coverage"],
        "extra_by_width": classes,
        "receipt_negatives": sum(data["negative"].values()),
        "incomplete": data["missing"],
        "measured_gain": None,
        "paired_loop": matrix["widths"][16]["difference"]["reduction"],
    }


def pack(raw):
    source = matches(raw)
    marks = historical(raw)
    resources = audit.workers(raw)
    physical = audit.listings(raw)
    numeric = audit.numeric(raw)
    projection = trace.project(raw, trace.replay(raw))
    same(projection, get(raw, "census493"))
    impact = costs(raw, projection)
    case = get(raw, "checked480")
    same(
        {k: case["result"][k] for k in get(raw, "expected480")}, get(raw, "expected480")
    )
    guard = get(raw, "guard480")
    formats = get(raw, "checked486")
    unit = get(raw, "final491")
    short = get(raw, "review483")
    need(
        physical["screened"] == [0, 56]
        and physical["selected"] == unit["key"] == "h130101"
        and not unit["permission"]
        and unit["complete"]
        and formats["result"]["programs"] == 56
        and formats["result"]["single_bit"] == 7798784
        and physical["original_missed"] == 1
        and physical["guarded_distinct"]
        and physical["listings"] == 99
        and physical["probes_erased"] == ["ap", "tp", "wp"]
        and resources["compiler_units"] == 16,
        "different experiment",
    )
    return {
        "schema": "j8_grouping_diagnostic.v1",
        "qualified_generation": None,
        "parent": "pj8x0",
        "parent_status": "experimental_offline",
        "parent_code": audit.im.HISTORICAL,
        "predecessor": sha(raw["report477.json"]),
        "source_tree": capture.ROOT,
        "model": get(raw, "source481")["model"],
        "model_scope": "four_block_cpu_capture",
        "compiler": "CUDA 12.8 / sm_86, offline",
        "historical": marks,
        "hypothesis": "reuse_Q4_rows_across_adjacent_expert_tiles",
        "evidence": "requested_bytes_and_simulated_warp_instructions",
        "forecast": source,
        "workers": resources,
        "contrast": physical,
        "numeric": numeric,
        "table": case["result"],
        "mutations": guard["mutated"],
        "format_checks": formats["result"],
        "physical": {
            "code": {k: v["code"] for k, v in unit["receipts"].items()},
            "registers": {k: v["registers"] for k, v in unit["receipts"].items()},
            "preserved_specializations": sum(
                v["specializations"] for v in unit["receipts"].values()
            ),
            "recompiled": True,
            "executed": False,
            "screen_ns": short["screen_ns"],
            "separate_ns": short["comparison_ns"],
        },
        "impact": impact,
        "counter_source": sha(raw["census493.json"]),
        "outcome": "extra_warp_instructions_on_every_profiled_map",
        "next_experiment": "reuse_repeated_scale_conversions_with_same_outputs_and_no_extra_barriers",
        "scope_limit": "no producer in the instruction comparison, no device stalls, cache timing or TTFT",
        "training_labels": 0,
        "new_gpu_actions": 0,
        "adopt": False,
        "g2": False,
        "service": False,
        "device_execution": False,
        "usd": 0,
        "ttft": None,
        "tokens_per_second": None,
        "cause_confirmed": False,
        "hardware_transfer": False,
        "vllm": None,
    }
