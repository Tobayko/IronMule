"""Recompute the qualification verdict for a two-order production HTTP archive."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter

from ironmule import (
    arrival_policy,
    layout_policy,
    mixed_policy,
    reduce_codegen,
    wave_policy,
)
from ironmule.numeric_plans import QUALITY_BOUND
from lab.portable_gpu import arrival_watch, paired_35b, profile_watch, wave_watch

ORDERS = (("A", "B", "AA"), ("B", "A", "AA"))
MODEL = "Qwen3.5-35B-A3B-Q4_K_M"
MODEL_SHA256 = "3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375"
COUNTERS = ("compact", "fallback")
NATIVE = layout_policy.NATIVE
IDENTITY = ("answer_sha256", "finish_reason", "prompt_tokens", "completion_tokens")


def _scope(scope):
    for key in ("gguf_sha256", "generated_sha256"):
        if not isinstance(scope[key], str) or re.fullmatch(r"[a-f0-9]{64}", scope[key]) is None:
            raise ValueError(f"invalid scope digest: {key}")
    if scope["model"] != MODEL or scope["gguf_sha256"] != MODEL_SHA256:
        raise ValueError("unexpected workload model")
    if scope["workloads"] != [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]:
        raise ValueError("unbound workloads")
    for key in ("hardware", "runtime"):
        if not isinstance(scope[key], (str, dict)) or not scope[key]:
            raise ValueError(f"missing scope identity: {key}")
    wave_watch.short_mmq_enabled(scope, scope.get("strategy"))
    wave_watch.pair_rendezvous_enabled(scope, scope.get("strategy"), compact=False)
    arrival_policy.parity_dispatch(scope, scope.get("strategy"))
    wave_policy.load_enabled(scope, scope.get("strategy"))
    wave_policy.stagger_enabled(scope, scope.get("strategy"))
    wave_policy.odd_enabled(scope, scope.get("strategy"))
    arrival_policy.partial_threshold(scope, scope.get("strategy"))
    if {"cold_handoff", "width_feedback"}.intersection(scope["runtime"]):
        from . import width_feedback

        width_feedback.validate(scope)
        arrival_policy.cold_handoff(scope, scope.get("strategy"))
    arrival_policy.packet_dispatch(scope, scope.get("strategy"))
    arrival_policy.late_pair_dispatch(scope, scope.get("strategy"))


def _strategy_equal(left, right):
    # Distinguish typed plan fields such as False and 0 during replay.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _early_copy(row):
    """Check long copy receipts, including startup waves that cannot earn activity."""
    if row["early"] is not None:
        if row["partial"] is not None or row["early"]["max_tokens"] != paired_35b.COPY_LIMIT:
            raise ValueError("ineligible early copy stream")
    elif (row["dispatch"]["consumers"] % 2 and row["streamed"] and not row["drained"]
          and row["first_us"] < row["dispatch"]["sent_us"]):
        # All copies are eligible. The first poll follows the command write,
        # so an earlier enqueue cannot first surface in a later poll.
        raise ValueError("unaccounted early copy stream")


def check_worker(state, scope, name, count, *, measured=False):
    """Match the loaded images, quality gate, request counts and assigned path."""
    strategy = scope.get("strategy") if name == "B" else None
    if not _strategy_equal(state.get("strategy"), strategy):
        raise ValueError(f"{name}: worker strategy differs from trial plan")
    profile_watch.snapshot(state, scope, name, count)
    prefill = state.get("prefill") or {}
    short = wave_watch.short_limit(scope, strategy)
    odd = wave_policy.odd_enabled(scope, strategy)
    short_mmq = wave_watch.short_mmq_enabled(scope, strategy)
    lead = wave_watch.lead_enabled(scope, strategy)
    if count or prefill:
        wave_watch.short_mmq_snapshot(prefill, short_mmq)
    if lead and (count or prefill):
        leads = prefill.get("moe_leads")
        if (type(leads) is not int or not 0 <= leads <= count // wave_watch.lead_minimum(strategy)
                or count == 2 and leads and prefill.get("calls")):
            raise ValueError(f"{name}: invalid mixed lead counter")
    elif "moe_leads" in prefill:
        raise ValueError(f"{name}: unexpected mixed lead counter")
    if any(key.startswith(("moe_short", "moe_odd")) and key not in wave_watch.SHORT_FIELDS for key in prefill):
        raise ValueError(f"{name}: unknown short prefill counters")
    if (short or odd) and (count or prefill):
        triples, quads = (prefill.get(k) for k in wave_watch.SHORT_FIELDS)
        if (type(triples) is not int or type(quads) is not int or min(triples, quads) < 0
                or 3 * triples + 4 * quads > count or quads and short != 4):
            raise ValueError(f"{name}: invalid short prefill counters")
        if odd and triples and (not measured or triples > prefill["calls"]
                                or prefill["rows"] < 129 * triples + 4 * (prefill["calls"] - triples)):
            raise ValueError(f"{name}: invalid odd triple counters")
    elif any(k in prefill for k in wave_watch.SHORT_FIELDS):
        raise ValueError(f"{name}: unexpected short prefill counters")
    if strategy and "layout" in strategy:
        if count:
            initial, calls = prefill.get("layout_start"), prefill.get("layout_calls")
            if (type(initial) is not int or type(calls) is not int or not 0 <= initial <= calls < 2**63
                    or (count > 1 and calls == initial)):
                raise ValueError(f"{name}: inactive or invalid device layout counter")
    elif "layout_calls" in prefill or "layout_start" in prefill:
        raise ValueError(f"{name}: unexpected layout dispatch")
    if strategy and "stripe_map" in strategy:
        if not wave_policy.enabled(scope):
            raise ValueError("column plan requires HTTP wave telemetry")
        if count:
            wave_policy.dispatch_delta([0]*9, prefill["stripe_calls"], strategy, 16)
    elif "stripe_calls" in prefill:
        raise ValueError("unexpected striped kernel counters")
    if strategy and "gather" in strategy:
        admission = state["admission"]
        if (any(type(admission[k]) is not int for k in ("limit_ms", "waits", "joins"))
                or admission["limit_ms"] != strategy["gather"]
                or not 0 <= admission["joins"] <= admission["waits"] <= count
                or not admission["limit_ms"] and admission["waits"]):
            raise ValueError(f"{name}: mismatched admission telemetry")
    elif "admission" in state:
        raise ValueError(f"{name}: unexpected admission telemetry")
    arrival_watch.snapshot(state, scope, strategy or {}, count)
    if not measured:
        for row in state.get("arrivals", {}).get("events", []):
            if row.get("partial") is not None:
                raise ValueError(f"{name}: partial stream activity during copy canary")
            if "early" in row:
                _early_copy(row)
    rendezvous = wave_watch.pair_rendezvous_enabled(scope, strategy, compact=name == "B")
    wave_watch.pair_rendezvous_snapshot(state, rendezvous, count)
    parity = arrival_policy.parity_dispatch(scope, strategy) and name == "B"
    wave_watch.odd_rendezvous_snapshot(state, parity, count)
    wave_watch.late_pair_snapshot(state, arrival_policy.late_pair_dispatch(scope, strategy), count)
    bins = wave_policy.load_enabled(scope, strategy) and strategy.get("bins") == 1
    wave_watch.bin_snapshot(state, bins, count)
    stagger = wave_policy.stagger_enabled(scope, strategy)
    wave_watch.cohort_snapshot(state, (strategy or {}).get("cohort") if stagger else None, count)
    wave_watch.join_snapshot(state, stagger and (strategy or {}).get("join") == 1, count)
    if lead and count and leads > state["arrivals"]["groups"]:
        raise ValueError(f"{name}: mixed leads exceed FIFO groups")
    if "group_equal_prompts" in scope["runtime"]:
        proposal = scope["runtime"]["group_equal_prompts"]
        grouped = name == "B" and proposal is True
        streams = state["streams"]
        if type(proposal) is not bool or streams["passes"] is not True:
            raise ValueError(f"{name}: unverified KV streams")
        if scope["runtime"].get("prefill_pair_limit") != 2:
            raise ValueError(f"{name}: unknown recurrent group bound")
        if grouped and (streams.get("grouped_greedy_match") is not True
                        or type(streams.get("grouped_calls")) is not int or streams["grouped_calls"] < 1):
            raise ValueError(f"{name}: grouped prefill did not pass its greedy comparison")
        # A newly started canary has no per-request counters until the first completion.
        if count:
            prefill = state["prefill"]
            if (prefill["enabled"] is not grouped or prefill["mode"] != ("all" if grouped else "off")
                    or any(type(prefill[k]) is not int or prefill[k] < 0 for k in ("calls", "prompts", "rows"))):
                raise ValueError(f"{name}: unexpected prefill mode")
            for field, switch in (("moe_triples", "triple"), ("moe_bursts", "burst")):
                if strategy and strategy.get(switch) == 1:
                    ceiling = prefill["calls"] if switch == "triple" else count
                    if type(prefill.get(field)) is not int or not 0 <= prefill[field] <= ceiling:
                        raise ValueError(f"{name}: invalid {field} counter")
                elif field in prefill:
                    raise ValueError(f"{name}: unexpected {field} counter")
            if grouped and count > 1:
                wide = prefill.get("moe_triples", 0) + prefill.get("moe_short_triples", 0)
                quads = prefill.get("moe_short_quads", 0)
                if not (wide + quads <= prefill["calls"]
                        and 0 < 2 * prefill["calls"] + wide + 2 * quads == prefill["prompts"] <= count
                        and prefill["rows"] >= 2 * prefill["prompts"]):
                    raise ValueError(f"{name}: grouped prefill did not run")
            elif any(prefill[k] for k in ("calls", "prompts", "rows")):
                raise ValueError(f"{name}: unexpected prefill activity")
    requests = state["requests"]
    if (any(type(requests[k]) is not int for k in ("completed", "failed", "cancelled"))
            or requests != {"completed": count, "failed": 0, "cancelled": 0}):
        raise ValueError(f"{name}: unrelated, missing or failed requests")
    gate = state["gate"]
    if type(gate) is not dict or type(gate.get("interval")) is not list or len(gate["interval"]) != 2:
        raise ValueError(f"{name}: malformed likelihood interval")
    low, high = gate["interval"]
    ratio = gate.get("ratio")
    if (gate.get("passes") is not True
            or not all(type(v) in (float, int) and math.isfinite(v) and v > 0
                       for v in (low, high, ratio)) or not low <= ratio <= high < QUALITY_BOUND):
        raise ValueError(f"{name}: invalid likelihood gate")
    if any(state["native"][key] != scope["binary"][lib]
           or not re.fullmatch(r"[a-f0-9]{64}", state["native"][key]) for key, lib in NATIVE.items()):
        raise ValueError(f"{name}: loaded image differs from trial build")
    if (state["gguf_sha256"] != scope["gguf_sha256"]
            or type(state["gpu_layers"]) is not int or (state["gpu_layers"] != -1 and state["gpu_layers"] <= 0)
            or state["argmax_on_device"] is not (name == "B")
            or any(type(state[key]) is not int or state[key] < 0 for key in COUNTERS)):
        raise ValueError(f"{name}: mismatched worker identity or invalid counters")
    expected = {"flash_attn": True, "kv_unified": False, "kv_f32": False}
    if state["settings"] != expected or any(type(v) is not bool for v in state["settings"].values()):
        raise ValueError(f"{name}: wrong flash attention or KV plan")


def _telemetry(arm, scope, name):
    before, after = arm["before"], arm["after"]
    completed = sum(len(wave["requests"]) for section in ("copy_waves", "quality_waves")
                    for wave in arm["result"][section])
    for state, count in ((before, 1), (after, 1 + completed)):
        check_worker(state, scope, name, count, measured=state is after)
    strategy = scope.get("strategy") if name == "B" else None
    if strategy:
        if "layout" in strategy:
            start, end = before["prefill"], after["prefill"]
            if (end["layout_start"] != start["layout_start"]
                    or end["layout_calls"] <= start["layout_calls"]):
                raise ValueError("no layout launches after warmup or changed counter origin")
            if wave_watch.short_mmq_enabled(scope, strategy):
                origin, warm = wave_watch.short_mmq_snapshot(start, True)
                final_origin, final_calls = wave_watch.short_mmq_snapshot(end, True)
                # The untimed HTTP warmup is a 149-token copy. Device work used
                # to initialize the worker may already be included in the origin.
                if warm != origin:
                    raise ValueError("unexpected short MMQ dispatch during HTTP copy warmup")
                if final_origin != origin or final_calls < warm:
                    raise ValueError("changed short MMQ counter origin or decreasing launches")
        if "stripe_map" in strategy:
            wave_policy.dispatch_delta(before["prefill"]["stripe_calls"], after["prefill"]["stripe_calls"],
                                       strategy, 16, require=True)
        if "gather" in strategy:
            waits, joins = (after["admission"][key] - before["admission"][key] for key in ("waits", "joins"))
            if not 0 <= joins <= waits:
                raise ValueError("invalid admission counter changes")
            if strategy["gather"] and not waits:
                raise ValueError("inactive scheduler edit: gather")
        for field, switch in (("moe_column_calls", "packed"), ("moe_ordered_steps", "ordered")):
            counters = [state["prefill"].get(field) for state in (before, after)]
            if not strategy.get(switch):
                if counters != [None, None]:
                    raise ValueError("unexpected scheduler dispatch")
                continue
            if (any(type(n) is not int or n < 0 for n in counters)
                    or counters[1] <= counters[0] or counters[1] > after["prefill"]["calls"]
                    or switch == "packed" and counters[1] != after["prefill"]["calls"]):
                raise ValueError("inactive scheduler edit")
        for field, switch in (("moe_triples", "triple"), ("moe_bursts", "burst")):
            if strategy.get(switch) == 1 and after["prefill"][field] <= before["prefill"][field]:
                raise ValueError(f"inactive scheduler edit: {field}")
        if strategy.get("triple") == 1:
            possible = 0
            for section in ("copy_waves", "quality_waves"):
                for wave in arm["result"][section]:
                    lengths = Counter(row["prompt_tokens"] for row in wave["requests"]
                                      if 128 <= row["prompt_tokens"] <= 170)
                    possible += sum(count // 3 for count in lengths.values())
            if after["prefill"]["moe_triples"] - before["prefill"]["moe_triples"] > possible:
                raise ValueError("triples exceed eligible same-length prompts")
    if before["gate"] != after["gate"]:
        raise ValueError(f"{name}: likelihood gate changed")
    if before["gpu_layers"] != after["gpu_layers"]:
        raise ValueError(f"{name}: GPU offload changed")
    compact, fallback = (after[key] - before[key] for key in COUNTERS)
    required = sum(row["completion_tokens"] for section in ("copy_waves", "quality_waves")
                   for wave in arm["result"][section] for row in wave["requests"])
    if fallback != 0 or (compact < required if name == "B" else compact != 0):
        raise ValueError(f"{name}: worker did not stay on its assigned decode path")
    return before["gpu_layers"]


def _specialization(scope):
    _scope(scope)
    if "strategy" in scope:
        from ironmule import evolution

        if not isinstance(scope["strategy"], dict):
            raise ValueError("invalid trial strategy")
        evolution.validate(scope["strategy"])
    if scope["runtime"]["group_equal_prompts"] is not True:
        raise ValueError("multi-generation trials require grouped prefill")
    shape = scope["shape"]
    if not isinstance(shape, list) or len(shape) != 2:
        raise ValueError("invalid reduction shape")
    source = reduce_codegen.for_trial(scope, shape)
    if hashlib.sha256(source).hexdigest() != scope["generated_sha256"]:
        raise ValueError("invalid generated reduction identity")


def _champion(scope, champion):
    _specialization(scope)
    if champion is None:
        return
    _specialization(champion)
    variant = {"shape", "generated_sha256", "binary", "strategy"}
    if ({k: v for k, v in scope.items() if k not in variant}
            != {k: v for k, v in champion.items() if k not in variant}):
        raise ValueError("champion and candidate use different trial bases")
    if ((champion["shape"] == scope["shape"] and _strategy_equal(champion.get("strategy"), scope.get("strategy")))
            or champion["binary"]["libggml-cuda.so"] == scope["binary"]["libggml-cuda.so"]):
        raise ValueError("champion and candidate must use distinct plans and CUDA images")


def _answers(result):
    return [tuple(row[key] for key in IDENTITY)
            for section in ("copy_waves", "quality_waves")
            for wave in result[section]
            for row in wave["requests"]]


def _performance(arms, order, reasons):
    comparisons = {}
    meaningful = False
    for load, candidate in arms["B"].items():
        comparisons[load] = {}
        for metric in paired_35b.HIGHER + paired_35b.LOWER:
            higher = metric in paired_35b.HIGHER
            stronger = max if higher else min
            a, aa = arms["A"][load][metric], arms["AA"][load][metric]
            control = stronger(a, aa)
            value = candidate[metric]
            if any(not math.isfinite(number) or number <= 0 for number in (a, aa, value)):
                raise ValueError(f"{order}: invalid {load} {metric}")
            gain = (value - control if higher else control - value) / control
            if not math.isfinite(gain):
                raise ValueError(f"{order}: unusable {load} {metric} ratio")
            comparisons[load][metric] = {"candidate": value, "A": a, "AA": aa,
                                         "stronger_control": control, "relative_gain": gain}
            if gain < 0:
                reasons.append(f"{order}: {load} {metric} regressed")
            meaningful |= gain > .01
    if not meaningful:
        reasons.append(f"{order}: no measured performance gain exceeds 1%")
    return comparisons


def _records(rounds):
    records = {}
    for load, metrics in rounds[0]["performance"].items():
        records[load] = {}
        for metric in metrics:
            rows = [{"order": period["order"], **period["performance"][load][metric]}
                    for period in rounds]
            stronger = max if metric in paired_35b.HIGHER else min
            records[load][metric] = {
                "best": stronger(rows, key=lambda row: row["candidate"]),
                "conservative": min(rows, key=lambda row: row["relative_gain"]),
            }
    return records


def _partial_activity(arm, threshold):
    """Attribute only new FIFO events to each wave after full trace replay."""
    fired = False
    previous = arm["before"]["arrivals"]
    for section in ("copy_waves", "quality_waves"):
        mixed = section == "quality_waves"
        for wave in arm["result"][section]:
            current = wave["worker"]["arrivals"]
            count = current["groups"] - previous["groups"]
            if not 1 <= count <= len(current["events"]):
                raise ValueError("missing partial stream wave evidence")
            # The frozen copy workload uses a longer limit. Every factual
            # request is a foreground stream with the same short output cap.
            if mixed and any(
                    r.get("hardware_probe", False) is not False or r.get("stream", True) is not True
                    or type(r.get("max_tokens", paired_35b.MAX_TOKENS)) is not int
                    or r.get("max_tokens", paired_35b.MAX_TOKENS) != paired_35b.MAX_TOKENS
                    for r in wave["requests"]):
                raise ValueError("ineligible partial stream workload")
            for row in current["events"][-count:]:
                marker = row["partial"]
                if marker is not None:
                    if not mixed or marker["max_tokens"] != paired_35b.MAX_TOKENS:
                        raise ValueError("partial stream outside eligible factual group")
                    fired = True
                elif mixed and row["depth"] <= 3 and threshold <= row["depth"] + row["drained"] < 16:
                    raise ValueError("eligible partial stream suffix drained directly")
            previous = current
    return fired


def _early_activity(arm):
    """Count only measured writes from new events after full FIFO replay."""
    previous = arm["before"]["arrivals"]
    fired = False
    for section in ("copy_waves", "quality_waves"):
        copy = section == "copy_waves"
        limit = paired_35b.COPY_LIMIT if copy else paired_35b.MAX_TOKENS
        for wave in arm["result"][section]:
            current = wave["worker"]["arrivals"]
            count = current["groups"] - previous["groups"]
            if not 1 <= count <= len(current["events"]):
                raise ValueError("missing early stream wave evidence")
            if any(r.get("hardware_probe", False) is not False or r.get("stream", True) is not True
                   or type(r.get("max_tokens", limit)) is not int or r.get("max_tokens", limit) != limit
                   for r in wave["requests"]):
                raise ValueError("ineligible early stream workload")
            for row in current["events"][-count:]:
                marker = row["early"]
                if copy:
                    _early_copy(row)
                elif marker is not None and (row["partial"] is None or marker["max_tokens"] != limit):
                    raise ValueError("ineligible early factual stream")
                fired |= marker is not None
            previous = current
    return fired


def _short_wave(arms, label, reasons):
    """Recompute the final two TTFTs independently of the 18-request pool."""
    times = {}
    for arm in arms:
        first, tail = arm["result"]["quality_waves"]
        rows = tail["requests"]
        # Replay has already checked the expected tasks, token lengths,
        # clocks and cumulative counters, including any earlier activation.
        long, short = (r["ttft_ms"] for r in rows)
        times[arm["name"]] = {"26": short, "55": long, "median": (short + long) / 2, "max": max(short, long)}
        if arm["name"] == "B":
            key = profile_watch.SHORT_FIELD
            if tail["worker"]["prefill"][key] - first["worker"]["prefill"][key] != 1:
                reasons.append(f"{label}: inactive short-first dispatch on final two requests")
            elif short >= long:
                reasons.append(f"{label}: shorter prompt did not receive the first token earlier")
    median = min(times[a]["median"] for a in ("A", "AA"))
    worst = min(times[a]["max"] for a in ("A", "AA"))
    if times["B"]["median"] >= median:
        reasons.append(f"{label}: short wave median TTFT did not improve")
    if times["B"]["max"] > worst:
        reasons.append(f"{label}: short wave maximum TTFT regressed")
    return times, times["B"]["median"] > median or times["B"]["max"] > worst


def _judge(archive):
    scope, rounds = archive["scope"], archive["rounds"]
    _scope(scope)
    from . import handoff_watch, mmvq_check, width_watch

    width_watch.verify(archive)
    profiled = profile_watch.inspect(archive)
    if "profile_live" in scope["runtime"] or "live_preflight" in archive:
        from . import profile_live_service

        profile_live_service.preflight(archive)
    short_wave = "strategy" in scope and "short_wave" in scope["runtime"]
    handoffs = handoff_watch.verify(archive)
    assigned = arrival_policy.cold_handoff(scope, scope.get("strategy"))
    if ("handoff" in archive) != assigned:
        raise ValueError("missing or unassigned handoff evidence")
    if assigned:
        from . import handoff_probe

        handoff_probe.verify(archive["handoff"], archive["confirmation"])
    mmvq_check.check_receipt(archive)
    if ("layout_test" in archive) != ("layout" in (scope.get("strategy") or {})):
        raise ValueError("missing or unassigned isolated layout test")
    learning = None
    champion = None
    origin = None
    if "champion" in archive:
        from . import watcher_learning

        champion = archive["champion"]
        _champion(scope, champion)
        if "strategy" in scope:
            from ironmule import evolution, ttft_policy

            screen = archive["screen"]
            if not isinstance(screen, dict):
                raise ValueError("invalid trial screen")
            evolution.validate_screen(screen, scope["strategy"], champion, history=archive["watch_history"])
            if not champion or scope["shape"] != champion["shape"]:
                raise ValueError("strategy must inherit its champion reduction")
            evolution.check_sample(archive["confirmation"], screen["rows"][0]["sample"])
            if ("prefix_dispatch" in archive["confirmation"]) != ("paired_prefix" in scope["runtime"]):
                raise ValueError("unbound prefix confirmation")
            if short_wave:
                first, second = archive["confirmation"]["short_wave"]
                if first[1] >= second[1]:
                    raise ValueError("unconfirmed short-first dispatch")
            ttft_policy.check_late_pair(archive["confirmation"],
                                        required=arrival_policy.late_pair_dispatch(scope, scope["strategy"]))
            mixed = archive["confirmation"].get("mixed", {})
            diagnosis = ("odd_triple" in scope["strategy"]
                         and scope["runtime"].get("odd_diagnosis") == wave_policy.ODD_DIAGNOSIS)
            if ("diagnosis" in mixed) != diagnosis:
                raise ValueError("unassigned or missing odd holdout diagnosis")
            if "gather" in scope["strategy"]:
                ttft_policy.check_dispatch(archive["confirmation"], scope["strategy"])
                if "layout" in scope["strategy"]:
                    from . import layout_check

                    layout_check.check_receipt(archive)
                    if screen["screen_binary"]["libggml-cuda.so"] == scope["binary"]["libggml-cuda.so"]:
                        raise ValueError("candidate still uses the screen image")
                    layout_policy.execution(archive["confirmation"], scope["strategy"], scope["binary"])
                    if ("bins" in scope["strategy"]
                            and archive["confirmation"]["mixed"]["bin_moves"] != [1, 1]):
                        raise ValueError("unconfirmed late sequence placement")
                    if wave_policy.odd_enabled(scope, scope["strategy"]):
                        action = mixed["stagger"].get("odd_triples")
                        if (type(mixed.get("odd_triples")) is not list
                                or not _strategy_equal(mixed["odd_triples"], [0, 1])
                                or type(action) is not int or action != 1):
                            raise ValueError("unconfirmed odd triple splits")
                    elif "odd_triples" in mixed or "odd_triples" in mixed.get("stagger", {}):
                        raise ValueError("unassigned odd triple splits")
                    if "join" in scope["strategy"]:
                        if type(mixed.get("join_steps")) is not list or not _strategy_equal(mixed["join_steps"], [0, 1]):
                            raise ValueError("unconfirmed synchronized decode splits")
                    elif "join_steps" in mixed or "joined" in mixed.get("stagger", {}):
                        raise ValueError("unassigned synchronized decode")
                    if wave_policy.stagger_enabled(scope, scope["strategy"]):
                        observed = mixed["stagger"]
                        if type(observed["split"]) is not int or observed["split"] != scope["runtime"]["stagger_prefix"]:
                            raise ValueError("unconfirmed observed split")
                        for flag, field in (("cohort", "deferred"), ("bins", "moves"), ("join", "joined")):
                            if flag in scope["strategy"]:
                                if type(observed.get(field)) is not int or observed[field] != 1:
                                    raise ValueError(f"unconfirmed observed split action: {flag}")
                            elif field in observed:
                                raise ValueError(f"unassigned observed split action: {flag}")
                elif "execution" in archive["confirmation"]:
                    raise ValueError("unexpected layout confirmation")
        history = archive["watch_history"]
        if not isinstance(history, list):
            raise ValueError("watch history must be a list")
        learning = watcher_learning.train(history)
        if "origin_binary" in archive:
            binary = archive["origin_binary"]
            if (champion is not None or not isinstance(binary, dict)
                    or not set(NATIVE.values()).issubset(binary)
                    or any(not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
                           for digest in binary.values())):
                raise ValueError("invalid stock origin binary")
            origin = dict(scope, binary=binary)
    elif "watch_history" in archive or "origin_binary" in archive or "strategy" in scope:
        raise ValueError("watch history, stock origin and strategies require a generation comparison")
    if not isinstance(rounds, list) or len(rounds) != len(ORDERS):
        raise ValueError("expected two complete trial orders")

    reasons, comparisons, layers = [], [], set()
    settings = None
    control_spread, performance_regression = 0., False
    # A shorter median can hide lower output capacity across the 16+2 waves.
    # Replay old verdicts with the original measurements and gates.
    mixed_metrics = paired_35b.LOWER
    if scope["runtime"].get("mixed_policy") == mixed_policy.VERSION:
        mixed_metrics += paired_35b.HIGHER
    matched_answers = True
    partial = arrival_policy.partial_threshold(scope, scope.get("strategy"))
    partial_fired = False
    early = arrival_policy.early_dispatch(scope, scope.get("strategy"))
    early_fired = False
    odd = wave_policy.odd_enabled(scope, scope.get("strategy"))
    odd_fired = False
    packet = arrival_policy.packet_dispatch(scope, scope.get("strategy"))
    packet_fired = False
    late_pair = arrival_policy.late_pair_dispatch(scope, scope.get("strategy"))
    late_pair_fired = False
    pairing, controls = [], []
    for period, seed, order in zip(rounds, paired_35b.SEEDS, ORDERS, strict=True):
        label = ",".join(order)
        arms = period["arms"]
        if (type(period["seed"]) is not int or period["seed"] != seed
                or not isinstance(arms, list) or tuple(arm["name"] for arm in arms) != order):
            raise ValueError(f"expected order {label} with seed {seed}")
        metrics, answers, quality = {}, {}, {}
        coverage = {}
        inactive_short_mmq = False
        for arm in arms:
            name, result = arm["name"], arm["result"]
            if learning is not None and any(arm[where]["fallback"] != 0 for where in ("before", "after")):
                raise ValueError(f"{label} {name}: observed decode fallback")
            if champion is not None and name in ("A", "AA"):
                layers.add(_telemetry(arm, champion, "B"))
            else:
                layers.add(_telemetry(arm, origin if origin is not None and name != "B" else scope, name))
            if settings is None:
                settings = arm["before"]["settings"]
            if (not isinstance(settings, dict) or not settings
                    or any(arm[where]["settings"] != settings for where in ("before", "after"))):
                raise ValueError("execution settings differ between measurements")
            if type(result["seed"]) is not int or result["seed"] != seed:
                raise ValueError(f"{label} {name}: result seed mismatch")
            metrics[name] = paired_35b.replay(result)
            target = scope if name == "B" else champion or {}
            observation = wave_watch.check(arm, scope, target.get("strategy"))
            packet_active = observation.pop("packet_active", False)
            packet_fired |= name == "B" and packet_active
            late_pair_active = observation.pop("late_pair_active", False)
            late_pair_fired |= name == "B" and late_pair_active
            threshold = partial if name == "B" else arrival_policy.partial_threshold(scope, target.get("strategy"))
            if threshold:
                active = _partial_activity(arm, threshold)
                partial_fired |= name == "B" and active
                if arrival_policy.early_dispatch(scope, target.get("strategy")):
                    active = _early_activity(arm)
                    early_fired |= name == "B" and active
            inactive_short_mmq |= observation.pop("inactive_short_mmq", False)
            inactive_wide = observation.pop("inactive_wide_lead", False)
            if name == "B":
                pairing.append(observation)
                if odd:
                    # Only replayed quality waves can raise the counter.
                    odd_fired |= (arm["after"]["prefill"]["moe_short_triples"]
                                  > arm["before"]["prefill"]["moe_short_triples"])
                if ("lead" in target.get("strategy", {})
                        and (inactive_wide or arm["after"]["prefill"]["moe_leads"] == arm["before"]["prefill"]["moe_leads"])):
                    reasons.append(f"{label}: inactive mixed lead dispatch")
                if ("join" in target.get("strategy", {})
                        and arm["after"]["prefill"]["moe_join_steps"] == arm["before"]["prefill"]["moe_join_steps"]):
                    reasons.append(f"{label}: inactive synchronized decode")
            elif arrival_policy.queued(scope):
                coverage[name] = [row[0] for row in observation["arrivals"]]
            answers[name] = _answers(result)
            quality[name] = {key: value for key, value in paired_35b._metrics(result["quality_waves"]).items()
                             if key in mixed_metrics}
            if any(not math.isfinite(value) or value <= 0 for value in quality[name].values()):
                raise ValueError(f"{label} {name}: invalid quality timings")
        if inactive_short_mmq:
            reasons.append(f"{label}: inactive short MMQ dispatch")
        controls.append(coverage)
        if not answers["A"] == answers["AA"] == answers["B"]:
            matched_answers = False
            reasons.append(f"{label}: answer digests, tokens or finish reasons differ")
        for metric in mixed_metrics:
            higher = metric in paired_35b.HIGHER
            control = (max if higher else min)(quality["A"][metric], quality["AA"][metric])
            value = quality["B"][metric]
            if (value < control if higher else value > control):
                reasons.append(f"{label}: quality {metric} regressed")
                performance_regression = True
        performance = _performance(metrics, label, reasons)
        if learning is not None:
            aggregate = performance["aggregate"]["output_tps"]
            a, aa = aggregate["A"], aggregate["AA"]
            control_spread = max(control_spread, abs(a - aa) / max(a, aa))
            performance_regression |= any(values["relative_gain"] < 0
                                          for load in performance.values() for values in load.values())
            gain = aggregate["relative_gain"]
            if gain <= .01:
                reasons.append(f"{label}: aggregate output_tps gain does not exceed 1%")
            elif gain <= learning["minimum_gain"]:
                reasons.append(f"{label}: aggregate output_tps does not clear the learned gain guard")
            if "triple" in scope.get("strategy", {}):
                if gain <= .02:
                    reasons.append(f"{label}: aggregate output_tps gain does not exceed the 2% TTFT trial floor")
                if performance["aggregate"]["ttft_p50_ms"]["relative_gain"] <= .01:
                    reasons.append(f"{label}: aggregate median TTFT improvement does not exceed 1%")
        comparison = {"order": label, "seed": seed, "quality": quality, "performance": performance}
        if short_wave:
            comparison["short_wave"], regressed = _short_wave(arms, label, reasons)
            performance_regression |= regressed
            if "paired_prefix" in scope["runtime"]:
                candidate = next(a for a in arms if a["name"] == "B")
                first, tail = candidate["result"]["quality_waves"]
                key = profile_watch.PREFIX_FIELD
                completed = tail["worker"]["prefill"][key] - first["worker"]["prefill"][key]
                comparison["prefix_dispatch"] = completed
                if completed != 1:
                    reasons.append(f"{label}: inactive paired prefix on final two requests")
            if "fifo_wake" in scope["runtime"]:
                candidate = next(a for a in arms if a["name"] == "B")
                counts = profile_watch.wake_counts(candidate)
                comparison["wake_joins"] = counts
                if not any(n and w["width"] in (4, 8) for w, n in zip(
                        candidate["result"]["copy_waves"], counts[:-2], strict=True)):
                    reasons.append(f"{label}: no FIFO wake join at four or eight clients")
                if not counts[-2]:
                    reasons.append(f"{label}: no FIFO wake join in the mixed group of sixteen")
            if "before_send" in scope["runtime"]:
                candidate = next(a for a in arms if a["name"] == "B")
                counts, capacity = profile_watch.before_counts(candidate)
                comparison.update(before_joins=counts, extra_pair_capacity=capacity)
                if not any(n and w["width"] in (4, 8) for w, n in zip(
                        candidate["result"]["copy_waves"], capacity, strict=True)):
                    reasons.append(f"{label}: no additional pre-send pair capacity at four or eight clients")
                if not counts[-2]:
                    reasons.append(f"{label}: no pre-send admission in the mixed group of sixteen")
        comparisons.append(comparison)

    if any(not delta for period in profiled.mixed for delta in period):
        reasons.append("inactive MMQ profile dispatch in a mixed HTTP wave")
    if profiled.inactive_pair:
        reasons.append("inactive MMQ profile dispatch in a paired HTTP wave")
    if partial and not partial_fired:
        reasons.append("inactive partial stream dispatch across both orders")
    if early and not early_fired:
        reasons.append("inactive early stream dispatch across both orders")
    if odd and not odd_fired:
        reasons.append("inactive odd triple dispatch across both orders")
    if packet and not packet_fired:
        reasons.append("inactive full packet dispatch across both orders")
    if assigned and not any(handoffs):
        reasons.append("inactive cold handoff across both mixed HTTP orders")
    if late_pair and not late_pair_fired:
        reasons.append("inactive late pair dispatch at four clients across both orders")
    if len(layers) != 1:
        raise ValueError("GPU offload differs across the trial arms")
    verdict = {"passed": not reasons, "status": "veto" if reasons else "passed", "reasons": reasons,
               "scope": scope, "rounds": comparisons, "records": _records(comparisons)}
    if learning is not None:
        verdict.update(champion=champion, learning=learning,
                       observation={"control_spread": control_spread,
                                    "performance_regression": performance_regression})
        if matched_answers and arrival_policy.enabled(scope):
            verdict["observation"]["arrival_orders"] = [order.pop("arrivals") for order in pairing]
            if arrival_policy.queued(scope):
                verdict["observation"]["fifo_controls"] = controls
        if matched_answers and wave_policy.enabled(scope):
            verdict["observation"]["pairing"] = {
                "orders": pairing, "gather": scope.get("strategy", {}).get("gather", 0)}
            if "late_pair_dispatch" in scope["runtime"] and scope.get("strategy"):
                verdict["observation"]["late_pair_orders"] = [
                    wave_watch.late_pair_report(next(arm for arm in period["arms"] if arm["name"] == "B"), scope)
                    for period in rounds]
        if matched_answers and "triple" in scope.get("strategy", {}) and "feedback" in archive["screen"]:
            from ironmule import ttft_feedback

            verdict["observation"]["feedback"] = ttft_feedback.observation(
                archive["screen"], scope["strategy"], archive["confirmation"], comparisons)
        if origin is not None:
            verdict["origin_binary"] = origin["binary"]
    return verdict


def judge(archive):
    """Return a fail-closed verdict. Invalid data cannot produce qualification records."""
    try:
        # Keep the entire report serializable, including caller-provided identity metadata.
        json.dumps(archive, allow_nan=False)
        return _judge(archive)
    except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError, RecursionError) as error:
        return {"passed": False, "status": "invalid", "reasons": [str(error)]}


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def main():
    try:
        verdict = judge(json.load(sys.stdin, object_pairs_hook=_unique_pairs))
    except (ValueError, RecursionError) as error:
        verdict = {"passed": False, "status": "invalid", "reasons": [str(error)]}
    print(json.dumps(verdict, allow_nan=False))


if __name__ == "__main__":
    main()
