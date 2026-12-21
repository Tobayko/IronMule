"""Per-load observations from an independently replayed, pinned paired study.

A complete trial may be vetoed even though a setting is worth *probing* for a
specific load. These records have no serving authority. Only the local watcher
can promote a newly measured combination against its actual parent.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from . import arrival_policy, experience, wave_policy
from ._experience_store import DB, DIGEST, encode, sha
from .ttft_feedback import CAPACITY
from .wave_policy import COLUMNS

KIND = "cuda.load.advice.v1"
LOADS = ("2", "4", "8", "16", "quality")
_METRICS = ("ttft_p50_ms", "ttft_p95_ms", "latency_p50_ms", "latency_p95_ms", *CAPACITY)
_ORDERS = (["A", "B", "AA"], ["B", "A", "AA"])
_COLUMNS = tuple(map(str, COLUMNS))
_CHOICES = {"stripe": (0, 8, 16, 32), "packed": (0, 1), "burst": (0, 1)}


def _require(ok):
    if not ok:
        raise ValueError("unbound load observation")


def _digest(value):
    return type(value) is str and DIGEST.fullmatch(value) is not None


def _positive(value):
    return type(value) in (float, int) and 0 < value < math.inf


def _task(scope):
    workloads = scope["workloads"]
    _require(_digest(scope["gguf_sha256"]) and type(scope["model"]) is str and scope["model"]
             and type(workloads) is list and len(workloads) == 2 and all(map(_digest, workloads))
             and workloads[0] != workloads[1])
    return sha(encode([scope["model"], scope["gguf_sha256"], workloads]))


def _identity(scope):
    return sha(encode({k: scope[k] for k in ("hardware", "runtime", "model", "gguf_sha256", "workloads")}))


def validate_compact(data):
    """Only public knob values and the pinned source digest may travel to a probe."""
    _require(type(data) is dict and data.keys() == {"source", "loads"} and _digest(data["source"]))
    loads = data["loads"]
    _require(type(loads) is dict and loads.keys() <= set(LOADS))
    for load, plan in loads.items():
        _require(type(plan) is dict and plan.keys() == _CHOICES.keys()
                 and all(type(plan[k]) is int and plan[k] in options for k, options in _CHOICES.items())
                 and (plan["stripe"] != 16 or load in _COLUMNS))


def _gains(order, load):
    """Recompute against the stronger of A and AA for each individual metric."""
    row = order["per_load"]
    recorded = order["relative_gains"][load]
    _require(set(row) == {"A", "AA", "B"} and set(recorded) == set(_METRICS)
             and all(row[name][load].keys() == recorded.keys() for name in row))
    result = {}
    for key in _METRICS:
        x, y, b = [row[name][load][key] for name in ("A", "AA", "B")]
        _require(all(map(_positive, (x, y, b))))
        ref = max(x, y) if key in CAPACITY else min(x, y)
        ratio = (b - ref if key in CAPACITY else ref - b) / ref
        _require(math.isfinite(ratio) and type(recorded[key]) in (float, int)
                 and ratio == recorded[key])
        result[key] = ratio
    return result


def _eligible(gains):
    return all(min(row.values()) >= 0 and max(row.values()) > 0 for row in gains)


def _diagnose(order, gains):
    """Keep losses and timing clues apart from candidate knobs. No causal inference."""
    frame_gaps = []
    waves = order["arrivals"]["B"]["width_two"]["copy"]
    _require(len(waves) == 4)
    for wave in waves:
        groups = wave["groups"]
        _require(1 <= len(groups) <= 2)
        for group in groups:
            n, extra = group["initial"], group["streamed"]
            _require(type(n) is type(extra) is int and n >= 1 and extra >= 0 and n + extra == 3 - len(groups))
            first, second = group["first_us"], group["second_us"]
            _require(type(first) is type(second) is int and 0 <= first < 2**53)
            if len(groups) == 1:
                _require(max(1, first) <= second < 2**53)
                frame_gaps.append(second - first)
            else:
                _require(second == 0)
    _require(frame_gaps == order["width_two"]["B"]["copy"]["first_to_second_us"])
    return {"max_second_gap_us": max(frame_gaps, default=None),
            "mixed_output_gain": gains["quality"]["output_tps"],
            "losses": {load: [k for k, v in row.items() if v < 0]
                       for load, row in gains.items() if min(row.values()) < 0}}


def _mixed_active(order, lead):
    panel = order["arrivals"]["B"]["quality"]
    short, uses = panel["short_mmq_calls_by_wave"], panel["lead_uses_by_wave"]
    _require(len(short) == len(uses) == 2 and all(type(n) is int and n >= 0 for n in (*short, *uses)))
    return (all(short) and (not lead or (uses[0] if lead == 3 else sum(uses)) > 0)
            and (not panel.get("join_enabled") or panel["join_steps_by_wave"][0] > 0))


def _knobs(strategy, load):
    knobs = {k: strategy[k] for k in _CHOICES}
    if "stripe_map" in strategy and load in _COLUMNS:
        knobs["stripe"] = strategy["stripe_map"][_COLUMNS.index(load)]
    return knobs


def _placement(panel, *, enabled, mode, action):
    moved = panel[f"{mode}_{action}_by_wave"]
    limits = panel[f"{mode}_capacity_bound_by_wave"]
    _require(panel[f"{mode}_enabled"] is enabled and type(moved) is type(limits) is list
             and len(moved) == len(limits) == 2
             and all(type(n) is type(m) is int and 0 <= n <= m and (not m or enabled)
                     for n, m in zip(moved, limits, strict=True))
             and type(panel[f"{mode}_{action}"]) is type(panel[f"{mode}_capacity_bound"]) is int
             and sum(moved) == panel[f"{mode}_{action}"] and sum(limits) == panel[f"{mode}_capacity_bound"])


def _check_joins(candidate, enabled):
    """Keep inactive late-arrival experiments out of mixed-load advice."""
    panel = candidate["quality"]
    _placement(panel, enabled=enabled, mode="join", action="steps")
    keys = ("join_steps", "join_early", "join_late", "join_capacity_bound")
    for key in keys:
        counts = panel[key + "_by_wave"]
        _require(type(counts) is list and len(counts) == 2 and all(type(n) is int and n >= 0 for n in counts)
                 and counts[1] == 0 and type(panel[key]) is int and counts[0] == panel[key]
                 and all(type(candidate[load][key]) is int and not candidate[load][key]
                         for load in (*_COLUMNS, "16", "aggregate")))
    steps, early, late, limit = (panel[k] for k in keys)
    _require(limit <= 3 and early >= 3 * steps and late >= 2 * steps
             and early + late <= min(16, 16 * steps) and type(panel["streamed"]) is int
             and late <= panel["streamed"] <= 18)


def _check_partial(candidate, threshold):
    """Reconcile both measured wave totals with the independently verified queue events."""
    panel = candidate["quality"]
    _require(panel["partial_enabled"] is bool(threshold))
    for key in ("partial_held", "partial_count"):
        _require(type(panel[key]) is int and panel[key] >= 0
                 and all(type(candidate[load][key]) is int and candidate[load][key] == 0
                         for load in (*_COLUMNS, "16", "aggregate")))
    waves = panel["partial_events_by_wave"]
    _require(type(waves) is list and len(waves) == 2 and waves[1] == []
             and type(waves[0]) is list and len(waves[0]) == panel["partial_count"]
             and (threshold or not waves[0]))
    held = admitted = streamed = 0
    for row in waves[0]:
        partial = row["partial"]
        width, depth = partial["width"], row["depth"]
        count, gaps = partial["matched"], partial["gaps_us"]
        _require(all(type(v) is int for v in (width, depth, count, row["streamed"], row["scan_us"],
                                              row["first_us"], row["drained"], row["joined"], row["limit_ms"]))
                 and type(partial["max_tokens"]) is int and partial["max_tokens"] == 32
                 and 1 <= depth <= 3 and threshold <= width < 16 and width == depth + count
                 and row["drained"] == row["joined"] == row["limit_ms"] == 0
                 and type(gaps) is list and 0 < count == len(gaps) <= row["streamed"]
                 and all(type(n) is int and 0 <= n <= row["scan_us"] for n in gaps)
                 and gaps == sorted(gaps) and row["first_us"] == gaps[0])
        held += count
        admitted += depth
        streamed += row["streamed"]
    _require(type(panel["streamed"]) is int and held == panel["partial_held"] <= streamed <= panel["streamed"] <= 18
             and admitted + streamed <= 16)


def _early_group(row, quality, *, packet=False):
    """Reconcile a recorded write with the original command and its served suffix."""
    write, trace = row["early"], row["dispatch"]
    fields = {"at_us", "sent", "matched", "gaps_us", "max_tokens"}
    if packet:
        fields.add("coalesced")
    _require(type(write) is dict and set(write) == fields
             and all(type(write[k]) is int for k in fields - {"gaps_us"})
             and type(trace) is dict and all(type(n) is int for n in trace.values())
             and set(trace) == {"consumers", "batch_us", "sent_us", "ready_us", "frame_us", "second_us"}
             and all(type(row[k]) is int for k in ("first_us", "scan_us", "drain_us", "depth", "drained",
                                                    "streamed", "capacity", "joined", "limit_ms", "waited_us")))
    gaps, initial = write["gaps_us"], trace["consumers"]
    if packet:
        complete = quality and initial + write["sent"] == 16
        _require(write["coalesced"] == (write["sent"] if complete else 0))
    _require(row["joined"] == row["limit_ms"] == row["waited_us"] == 0
             and 1 <= row["depth"] <= initial == row["depth"] + row["drained"]
             and type(gaps) is list and 0 < write["matched"] == write["sent"] == len(gaps)
             <= row["streamed"] <= 16 - initial and row["capacity"] == 16
             and 0 <= trace["batch_us"] <= row["scan_us"] <= row["drain_us"] <= trace["sent_us"]
             <= write["at_us"] <= trace["ready_us"] <= trace["frame_us"] <= trace["second_us"] < 2**53
             and trace["second_us"] > 0 and all(type(g) is int and 0 <= g <= write["at_us"] for g in gaps)
             and gaps == sorted(gaps))
    direct = row["drain_gaps_us"]
    _require(type(direct) is list and len(direct) == row["drained"]
             and all(type(g) is int and 0 <= g <= row["scan_us"] for g in direct)
             and direct == sorted(direct) and row["first_us"] == (direct or gaps)[0])
    if quality:
        _require(type(row["partial"]) is dict and row["drained"] == 0)
        held = row["partial"]["gaps_us"]
        _require(write["max_tokens"] == 32 and gaps[:len(held)] == held
                 and all(g >= row["drain_us"] for g in gaps[len(held):]))
        # The packet snapshot also precedes the first command when a
        # smaller captured suffix still needs a separate join write.
        if packet:
            _require(gaps[-1] <= trace["sent_us"])
    else:
        _require(row["partial"] is None and write["max_tokens"] == 128 and initial % 2
                 and gaps[0] >= row["drain_us"])
    return initial + row["streamed"]


def _check_early(candidate, enabled, *, packet=False):
    """Only newly written, fully matched events can appear in the pinned wave partitions."""
    copies = tuple(w for w in (2, 4, 8, 16, 8, 4, 2) for _ in range(2))
    partitions = {"aggregate": copies, "quality": (16, 2)}
    for load in (*_COLUMNS, "16"):
        partitions[load] = tuple(w for w in copies if w == int(load))
    for load, widths in partitions.items():
        panel = candidate[load]
        waves = panel["early_events_by_wave"]
        _require(panel["early_enabled"] is enabled and type(waves) is list
                 and all(type(panel[k]) is int and panel[k] >= 0 for k in (
                     "waves", "requests", "early_count", "early_sent", "groups", "drain_checks",
                     "drained", "initial", "joined", "streamed"))
                 and len(waves) == panel["waves"] == len(widths) and panel["requests"] == sum(widths)
                 and sum(panel[k] for k in ("initial", "joined", "drained", "streamed")) == panel["requests"])
        if load == "quality":
            _require(encode(waves) == encode(panel["partial_events_by_wave"]))
        elif load != "aggregate":
            aggregate = candidate["aggregate"]["early_events_by_wave"]
            _require(encode(waves) == encode([w for w, n in zip(aggregate, copies, strict=True) if n == int(load)]))
        for index, (rows, width) in enumerate(zip(waves, widths, strict=True)):
            _require(type(rows) is list and (enabled or not rows)
                     and sum(_early_group(row, load == "quality", packet=packet) for row in rows) <= width)
            if packet and load == "quality" and any(r["early"]["coalesced"] for r in rows):
                # The two pinned factual waves contain six eligible pairs
                # followed by two dissimilar prompts. No partial first step.
                _require(index == 0 and len(rows) == 1 and panel["groups"] in (2, 3)
                         and encode(panel["prefill_pairs_by_wave"]) == encode([6, 0])
                         and type(panel["prefill_pairs"]) is int and panel["prefill_pairs"] == 6
                         and type(panel["grouped"]) is int and panel["grouped"] == 12
                         and all(type(panel[k]) is int and panel[k] == 0
                                 for k in ("short_triples", "short_quads", "long_triples")))
                # No late cohort in a single full command. Its two-request
                # companion is also too small for a bin move.
                if "bin_moves_by_wave" in panel:
                    _require(encode(panel["bin_moves_by_wave"]) == encode([0, 0]))
                for launches, groups in zip(panel["short_mmq_calls_by_wave"], (10, 2), strict=True):
                    _require(type(launches) is int and 39 * groups <= launches <= 40 * groups)
            if load == "2" and rows:
                trace = rows[0]["dispatch"]
                expected = [{"initial": 1, "streamed": 1, "first_us": trace["frame_us"],
                             "second_us": trace["second_us"]}]
                _require(encode(candidate["width_two"]["copy"][index]["groups"]) == encode(expected))
        fired = [r for rows in waves for r in rows]
        # Every group without an early write still needs an initial request.
        minimum_initial = sum(r["depth"] for r in fired) + panel["groups"] - len(fired)
        _require(panel["waves"] <= panel["groups"] <= panel["initial"] and (not enabled or not panel["joined"])
                 and panel["early_count"] == len(fired) <= panel["drain_checks"] <= panel["groups"]
                 and panel["early_sent"] == sum(r["early"]["sent"] for r in fired)
                 and sum(r["streamed"] for r in fired) <= panel["streamed"]
                 and minimum_initial <= panel["initial"]
                 and sum(r["drained"] for r in fired) <= panel["drained"])


def _odd_counts(candidate, assigned):
    """Reconcile the selective triple against the two pinned mixed workloads."""
    for load in (*LOADS, "aggregate"):
        row = candidate[load]
        for key in ("short_triples", "short_quads", "long_triples"):
            limit = int(assigned and load == "quality" and key == "short_triples")
            _require(type(row[key]) is int and 0 <= row[key] <= limit)
    mixed = candidate["quality"]
    # Each wide wave has five 55-token requests. They are the only ones
    # above 42 tokens. The final two prompts have different lengths.
    pairs, wide = mixed["prefill_pairs"], mixed["short_triples"]
    _require(mixed["odd_triple_enabled"] is assigned
             and encode(mixed["odd_triples_by_wave"]) == encode([wide, 0])
             and encode(mixed["prefill_pairs_by_wave"]) == encode([pairs, 0])
             and type(pairs) is int and 0 <= pairs <= 6 - wide
             and type(mixed["grouped"]) is int and mixed["grouped"] == 2 * pairs + 3 * wide)
    # Only the triple is above the 128-row short-MMQ limit.
    for launches, groups in zip(mixed["short_mmq_calls_by_wave"], (16 - pairs - 3 * wide, 2), strict=True):
        _require(type(launches) is int and (not launches or 39 * groups <= launches <= 40 * groups))
    return bool(wide)


def _late_counts(panel, assigned):
    """Reconcile the four measured waves only. A wider catch cannot earn four-way credit."""
    data = panel["4"]
    fields = ("late_pair_checks", "late_pair_catches", "late_pair_calls", "late_pair_rows")
    _require({k for k in data if k.startswith("late_pair_")} == {*fields, "late_pair_enabled"}
             and data["late_pair_enabled"] is assigned
             and all(type(data[k]) is list and len(data[k]) == 4 and all(type(n) is int for n in data[k])
                     for k in fields))
    for check, hit, calls, rows in zip(*(data[k] for k in fields), strict=True):
        _require(0 <= hit <= check <= int(assigned) and check + hit <= calls <= 2
                 and rows == calls * 298 and (not check or calls == 1 + hit))
    calls = data["late_pair_calls"]
    _require(all(type(data[k]) is int and data[k] == v for k, v in (
        ("waves", 4), ("requests", 16), ("prefill_pairs", sum(calls)), ("grouped", 2 * sum(calls)),
        ("ungrouped", 16 - 2 * sum(calls)), ("incompletely_grouped_waves", sum(n < 2 for n in calls)))))
    return sum(data["late_pair_catches"])


def _early_status(result, enabled, *, odd=None, packet=False, late=None):
    """Keep inactive trials as diagnostics, never as qualified scheduling changes."""
    panels = [o["arrivals"]["B"] for o in result["orders"]]
    observed = any(p["quality"]["partial_count"] for p in panels)
    active = any(p[k]["early_count"] for p in panels for k in ("quality", "aggregate"))
    labels = ("inactive partial stream dispatch across both orders",
              "inactive early stream dispatch across both orders")
    required = [(enabled, observed), (enabled, active)]
    exercised = False
    if odd is not None:
        counts = [_odd_counts(panel, odd) for panel in panels]
        exercised = any(counts)
        labels += ("inactive odd triple dispatch across both orders",)
        required.append((odd, exercised))
    if packet:
        exercised = any(row["early"]["coalesced"] for p in panels
                        for wave in p["quality"]["early_events_by_wave"] for row in wave)
    labels += ("inactive full packet dispatch across both orders",)
    required.append((packet, exercised))
    labels += ("inactive late pair dispatch at four clients across both orders",)
    if late is None:
        _require(not any(k.startswith("late_pair_") for panel in panels for k in panel.get("4", {})))
        required.append((False, False))
    else:
        counts = [_late_counts(p, late) for p in panels]
        required.append((late, any(counts)))
    suffix = [s for s, (needed, used) in zip(labels, required, strict=True) if needed and not used]
    reasons = result["reasons"]
    _require((enabled or not active) and (not observed or active)
             and type(reasons) is list and result["qualified"] is (not reasons)
             and [reason for reason in reasons if reason in labels] == suffix
             and (not suffix or reasons[-len(suffix):] == suffix))
    return exercised


def _dispatch(scope, strategy, orders):
    """Bind the plan to its measured HTTP columns, including new 16-way dispatch."""
    runtime = scope["runtime"]
    _require(arrival_policy.dual_dispatch(scope, strategy))
    mapping = strategy.get("stripe_map", [0] * len(COLUMNS))
    selected = {k for k, v in zip(_COLUMNS, mapping, strict=True) if v}
    adaptive = "load_dispatch" in runtime
    stagger = wave_policy.stagger_enabled(scope, strategy)
    if adaptive:
        _require(runtime["load_dispatch"] == "load-aware-v1" and selected
                 and runtime["parity_dispatch"] == arrival_policy.PARITY)
        validate_compact(runtime["load_advice"])
    else:
        _require("load_advice" not in runtime and 16 not in mapping and "bins" not in strategy)
    for order in orders:
        candidate = order["arrivals"]["B"]
        if "odd_dispatch" not in runtime:
            _require(not {"odd_triple_enabled", "odd_triples_by_wave"}.intersection(candidate["quality"]))
        if "early_dispatch" in runtime:
            _check_early(candidate, arrival_policy.early_dispatch(scope, strategy),
                         packet=arrival_policy.packet_dispatch(scope, strategy))
        else:
            _require(not any(k.startswith("early_") for load in (*LOADS, "aggregate") for k in candidate[load]))
        for width in _COLUMNS:
            calls = candidate[width].get("stripe_calls", {})
            _require(set(calls) == selected and all(type(v) is int and 0 <= v < 2**63
                     and (not v or int(k) <= int(width)) for k, v in calls.items())
                     and (width not in selected or calls[width] > 0))
        if adaptive:
            panel = candidate["quality"]
            if "partial_dispatch" in runtime:
                _check_partial(candidate, arrival_policy.partial_threshold(scope, strategy))
            else:
                _require(not any(k.startswith("partial_") for k in panel))
            if "join_dispatch" in runtime:
                _check_joins(candidate, "join" in strategy)
            else:
                _require(not any(k.startswith("join_") for k in panel))
            _placement(panel, enabled="bins" in strategy, mode="bin", action="moves")
            if stagger:
                _placement(panel, enabled="cohort" in strategy, mode="cohort", action="deferrals")
                _require(panel["cohort_capacity_bound_by_wave"][1] == 0)
                for load in (*_COLUMNS, "16", "aggregate"):
                    _require(all(type(candidate[load][k]) is int and candidate[load][k] == 0
                                 for k in ("cohort_deferrals", "cohort_capacity_bound")))
            else:
                _require(not any(k.startswith("cohort_") for k in panel))


def _read(report, source):
    from . import evolution, layout_policy

    scope = report["scope"]
    trials = report["trials"]
    parent = trials[0]["event"]
    origin, children = report["records"]
    _require(report["serving_authorized"] is False and report["import_authorized"] is False
             and report["audit_verified"] is True and report["rollback_verified"] is True
             and 2 <= len(trials) == len(report["raw_recalculation"])
             and report["answers"] == 636 * len(trials)
             and _digest(parent) and _digest(scope["hardware"]["device_sha256"])
             and origin["parent"] is None and _digest(origin["origin_binary_sha256"])
             and children["parent"] == parent and children["origin_binary_sha256"] is None
             and origin["scope_sha256"] == children["scope_sha256"] == _identity(scope))
    binding = {"task": _task(scope), "device": sha(encode(scope["hardware"])), "scope": _identity(scope),
               "original": origin["origin_binary_sha256"], "parent": parent,
               "champion": sha(encode(scope)), "source": source}
    records, diagnostics, seen = {}, [], set()
    for i, (trial, result) in enumerate(zip(trials, report["raw_recalculation"], strict=True)):
        event, orders = trial["event"], result["orders"]
        upper = result["max_perplexity_ratio_upper"]
        passed = trial["status"] == "passed"
        _require(trial["status"] in ("passed", "veto") and passed is result["qualified"]
                 and _digest(event) and event == result["decision"] and event not in seen
                 and trial["active"] == result["retained"] == (event if passed else parent)
                 and trial["parent"] == (parent if i else None)
                 and (passed if not i else not passed or i == len(trials)-1)
                 and trial["generation"] == 1 + int(bool(i) and passed)
                 and trial["shape"] == scope["shape"]
                 and trial["answers"] == result["correct"] == 636 and result["quality_correct"] == 108
                 and result["quality_by_category"] == {"arithmetic": 36, "extraction": 36, "facts": 36}
                 and result["matched"] is True and _positive(upper) and upper < 1.005
                 and tuple(o["order"] for o in orders) == _ORDERS
                 and [o["seed"] for o in orders] == [44021, 44117])
        seen.add(event)
        gains = [{load: _gains(order, load) for load in (*LOADS, "aggregate")} for order in orders]
        if not i:
            _require(all(min(order[k].values()) >= 0 for order in gains for k in (*LOADS, "aggregate"))
                     and all(order["aggregate"]["output_tps"] > 0.01 for order in gains))
            continue
        strategy = trial["strategy"]
        evolution.validate(strategy)
        layout_policy.bind(strategy, parent)
        _dispatch(scope, strategy, orders)
        diagnostics.append({"event": event, "orders": [_diagnose(o, g) for o, g in zip(orders, gains, strict=True)]})
        mixed = all(_mixed_active(o, strategy.get("lead")) for o in orders)
        if passed and "join" in strategy:
            _require(mixed)
        if arrival_policy.partial_threshold(scope, strategy):
            observed = any(o["arrivals"]["B"]["quality"]["partial_count"] for o in orders)
            _require(not passed or observed)
            mixed &= observed
        if "early_dispatch" in scope["runtime"]:
            odd = "odd_triple" in strategy if "odd_dispatch" in scope["runtime"] else None
            packet = arrival_policy.packet_dispatch(scope, strategy)
            late = (arrival_policy.late_pair_dispatch(scope, strategy)
                    if "late_pair_dispatch" in scope["runtime"] else None)
            exercised = _early_status(result, arrival_policy.early_dispatch(scope, strategy),
                                      odd=odd, packet=packet, late=late)
            if odd or packet:
                mixed &= exercised
        for load in LOADS:
            if load == "4" and arrival_policy.late_pair_dispatch(scope, strategy) and not any(
                    _late_counts(o["arrivals"]["B"], True) for o in orders):
                continue
            pair = [row[load] for row in gains]
            if not _eligible(pair) or (load == "quality" and not mixed):
                continue
            # Maximize the weakest margin among all fourteen measurements.
            floor = min(min(row.values()) for row in pair)
            if load not in records or floor > records[load]["floor"]:
                records[load] = {"event": event, "floor": floor, "gains": pair,
                                 "knobs": _knobs(strategy, load)}
    _require(report["reported_winner"] == trials[-1]["active"]
             and report["promotions"] == 1 + int(trials[-1]["status"] == "passed"))
    return {"binding": binding, "records": records, "diagnostics": diagnostics, "serving_authorized": False}


def extract(raw: bytes, *, expected_sha256: str) -> dict:
    """Read canonical measurement.json *after* independent replay against its pinned digest."""
    _require(type(raw) is bytes and len(raw) <= 8 << 20 and sha(raw) == expected_sha256)
    try:
        report = json.loads(raw)
        _require(encode(report) == raw)
        profile = _read(report, expected_sha256)
        _validate_profile(profile)
        return profile
    except (AttributeError, IndexError, KeyError, TypeError, RecursionError, OverflowError) as error:
        raise ValueError("invalid load measurement") from error


def compact(profile):
    """Return no device ID, generated code, benchmark values or production permission."""
    _validate_profile(profile)
    return {"source": profile["binding"]["source"],
            "loads": {k: dict(v["knobs"]) for k, v in profile["records"].items()}}


def proposal(profile, scope):
    """Only the same model and workloads may use settings as search suggestions."""
    return compact(profile) if _task(scope) == profile["binding"]["task"] else None


def hint(profile, scope, *, parent, load):
    """Unknown loads stay on the local champion. Every hint requires fresh local qualification."""
    probe = proposal(profile, scope)
    mode, choice = "fallback", None
    if probe and str(load) in probe["loads"] and _digest(parent) and _digest(scope["hardware"]["device_sha256"]):
        binding = profile["binding"]
        local = parent == binding["parent"] and sha(encode(scope)) == binding["champion"]
        mode, choice = ("local_probe" if local else "transfer_probe"), probe["loads"][str(load)]
    return {"mode": mode, "knobs": choice, "serving_authorized": False}


def fit_stagger(observations):
    """Propose one extra direct probe from paired 16-request quality waves.

    Only one scheduler group can account for the complete HTTP wave. Favor
    the weaker order first. Neither of the two fixed controls is replaced.
    """
    counts = [Counter(), Counter()]
    _require(type(observations) is list and observations)
    for pair in observations:
        _require(type(pair) is list and len(pair) == 2)
        for groups, support in zip(pair, counts, strict=True):
            _require(type(groups) is list and 1 <= len(groups) <= 16)
            for group in groups:
                _require(type(group) is list and len(group) == 2)
                initial, streamed = group
                _require(type(initial) is type(streamed) is int and initial > 0 and streamed >= 0)
            _require(sum(a + b for a, b in groups) == 16)
            if len(groups) == 1 and groups[0][0] in wave_policy.PREFIXES:
                support[groups[0][0]] += 1
    both = counts[0].keys() & counts[1].keys()
    return min(both, key=lambda n: (-min(c[n] for c in counts), -sum(c[n] for c in counts), n), default=None)


def _validate_profile(profile):
    """Refuse extra user data and unverified or imported activation flags in the sidecar."""
    fields = {"binding", "records", "diagnostics", "serving_authorized"}
    _require(type(profile) is dict and set(profile) - {"stagger"} == fields
             and profile["serving_authorized"] is False and type(profile["diagnostics"]) is list
             and profile["diagnostics"] and type(profile["records"]) is dict)
    if "stagger" in profile:
        fit_stagger(profile["stagger"])
        _require(len(profile["stagger"]) == len(profile["diagnostics"]))
    binding = profile["binding"]
    _require(set(binding) == {"task", "device", "scope", "original", "parent", "champion", "source"}
             and all(map(_digest, binding.values())))
    events = set()
    for entry in profile["diagnostics"]:
        _require(set(entry) == {"event", "orders"} and _digest(entry["event"])
                 and entry["event"] not in events and len(entry["orders"]) == 2)
        events.add(entry["event"])
        for order in entry["orders"]:
            _require(set(order) == {"max_second_gap_us", "mixed_output_gain", "losses"})
            gap, gain = order["max_second_gap_us"], order["mixed_output_gain"]
            _require((gap is None or type(gap) is int and 0 <= gap < 2**53)
                     and type(gain) in (float, int) and math.isfinite(gain))
            _require(type(order["losses"]) is dict and set(order["losses"]) <= {*LOADS, "aggregate"}
                     and all(type(keys) is list and set(keys) <= set(_METRICS) for keys in order["losses"].values()))
    for record in profile["records"].values():
        _require(set(record) == {"event", "floor", "gains", "knobs"} and record["event"] in events)
        pair = record["gains"]
        _require(type(pair) is list and len(pair) == 2 and type(record["floor"]) in (float, int)
                 and all(type(row) is dict and set(row) == set(_METRICS) for row in pair)
                 and all(type(v) in (float, int) and math.isfinite(v) for row in pair for v in row.values())
                 and _eligible(pair) and min(min(row.values()) for row in pair) == record["floor"])
    validate_compact({"source": binding["source"], "loads": {k: v["knobs"] for k, v in profile["records"].items()}})


def store(root, profile):
    """Append atomically to a separate private experience journal. Return its immutable local ID."""
    _validate_profile(profile)
    return experience.Memory(Path(root) / "load-advice").append(KIND, profile["binding"], profile)


def restore(root, digest):
    """Only the requested local entry may resume. Never substitute a previous or imported observation."""
    memory = experience.Memory(Path(root) / "load-advice")
    _require(_digest(digest) and (memory.root / DB).is_file())
    for row in memory.entries(kind=KIND):
        if row["id"] == digest:
            _require(not row["imported"] and row["scope"] == row["payload"]["binding"])
            _validate_profile(row["payload"])
            return row["payload"]
    raise ValueError("missing local load observation")
