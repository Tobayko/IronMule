"""Read-only monitor for local inference and benchmark progress."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

STATUSES = {"preparing", "running", "complete", "error", "timeout"}
WIDTH_SELECTION = {
    "adaptive": "Eligible configurations available",
    "fixed": "Fixed by IRONMULE_GGML_SEQS",
    "disabled": "Switching disabled by IRONMULE_GGML_AGENT",
    "streams": "Fixed for stream scheduling",
    "no_timings": "No usable width timings",
    "no_alternative": "No eligible alternative configuration",
}
STAGES = {"initializing", "preflight", "starting", "warmup", "benchmark", "quality", "learning", "evaluating", "finished"}
ERRORS = {"launch_failed", "identity_unverified", "measurement_failed", "learning_failed", "budget_exhausted",
          "invalid_input"}
DEPLOYMENT_SCHEMA = "ironmule.deployment-comparison.v1"
PREFILL_SCHEMA = "ironmule.prefill-http.v1"
# The standalone watch gateway bundles only live_view and live_page, without the comparison runner.
TPOT_DEFINITION = "visible_span_per_completion_token_after_first"
GAP_DEFINITION = "non_whitespace_sse_intervals"
PREFILL_ARMS = {"stock", "batch", "shared"}
DEPLOYMENTS = {"ironmule_gguf", "vllm_awq"}
DEPLOYMENT_STAGES = STAGES | {"hashing", "verifying_prompts", "verified"}
VERDICTS = {"pending", "incomplete", "does_not_qualify", "qualifies"}
ENGINES = {"ironmule", "vllm", "llama_cpp"}
REASONS = {"comparison_interrupted", "invalid_measurement", "duplicate_measurement", "nondefault_vllm_configuration",
           "insufficient_repeats_or_loads", "missing_arm", "throughput_margin", "first_token_regressed",
           "request_rate_regressed", "quality_regressed", "uninformative_quality_reference",
           "served_prompt_lengths_differ", "failed_arm", "prompt_ids_unmatched", "unverified_device_placement",
           "stock_provenance_unverified", "generated_lengths_or_stops_differ", *ERRORS}
LEARNING = {"deferred", "qualified", "retained_incumbent", "error"}
PROVIDER_EVENTS = {
    "prefill_http": "Measuring IronMule prompt processing",
    "fetch_awq": "Downloading Qwen3-32B AWQ", "fetch_gguf": "Downloading Qwen3-32B GGUF",
    "tokenizer": "Preparing the shared tokenizer", "production_compare": "Comparing GGUF and AWQ deployments",
    "error": "Remote workload failed", "cleanup_verified": "Confirmed instance shutdown",
    "local_preflight": "Checking local prerequisites", "preflight": "Checking runtime",
    "create_requested": "Requested a GPU", "pod_booting": "Starting GPU instance",
    "container_boot": "Starting container", "awaiting_bundle": "Waiting for benchmark files",
    "verify_bundle": "Verifying benchmark files", "bootstrap_runtime": "Preparing runtime",
    "fetch_qwen3_06b": "Downloading Qwen3-0.6B", "tokenizer_qwen3_06b": "Preparing Qwen3-0.6B tokenizer",
    "compare_qwen3_06b": "Comparing Qwen3-0.6B", "fetch_qwen3_32b": "Downloading Qwen3-32B",
    "tokenizer_qwen3_32b": "Preparing Qwen3-32B tokenizer", "compare_qwen3_32b": "Comparing Qwen3-32B",
    "readiness_qwen3_06b": "Checking Qwen3-0.6B server readiness",
    "readiness_qwen3_32b": "Checking Qwen3-32B server readiness",
    "readiness_saved_qwen3_06b": "Saved Qwen3-0.6B readiness results",
    "readiness_saved_qwen3_32b": "Saved Qwen3-32B readiness results",
    "bundle_timeout": "Benchmark file transfer timed out", "finished": "Finished remote workload",
    "cleanup_requested": "Requested instance shutdown", "operator_deadline": "Reached the time limit",
    "operator_interrupted": "Remote run interrupted", "operator_error": "Remote setup failed",
}
LABEL = re.compile(r"[\w ./+():@-]{1,180}\Z")
CONFIG = re.compile(r"w\d+(?:-(?:fa|uni|f32|kv8))*\Z")


def provider_event(value):
    if isinstance(value, str):
        return PROVIDER_EVENTS.get(value.replace("-", "_"))
    return None


def number(value):
    if type(value) is int and value.bit_length() > 1023:
        return None  # an oversized JSON integer cannot be converted to a finite float
    return value if type(value) in (float, int) and math.isfinite(value) and value >= 0 else None


def label(value):
    if not isinstance(value, str):
        return None
    if value.startswith(("/", "~", "\\")) or "\\" in value:
        value = value.replace("\\", "/").rsplit("/", 1)[-1]
    return value if LABEL.fullmatch(value) else None


def timestamp(value):
    if not isinstance(value, str) or len(value) > 45:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.isoformat() if parsed.tzinfo is not None else None


def progress_path(service=None, explicit=None):
    given = explicit or os.environ.get("IRONMULE_BENCH_PROGRESS")
    if given:
        return Path(given).expanduser()
    root = getattr(getattr(service, "store", None), "root", None)
    if root is None:
        from .state import ProductStore

        root = ProductStore().root
    return Path(root) / "benchmark-progress.json"


def _deployment_pairs(pairs):
    """Descriptive ratios are emitted only for pairs verified by the deployment runner."""
    if not isinstance(pairs, list):
        raise TypeError("invalid paired workloads")
    result = []
    for item in pairs[-80:]:
        if not isinstance(item, dict):
            raise TypeError("invalid pair")
        row = {k: number(item.get(k)) for k in ("repeat", "concurrency", "tokens_per_second_ratio",
                                                "requests_per_second_ratio", "ttft_p95_ratio")}
        quality = item.get("quality_correct") or {}
        total = item.get("quality_total")
        counts = [quality.get(k) for k in ("ironmule_gguf", "vllm_awq")] if isinstance(quality, dict) else []
        if (len(counts) != 2 or type(total) is not int or total <= 0 or
                any(type(x) is not int or not 0 <= x <= total for x in counts)):
            continue
        match = item.get("output_tokens_and_stops_match")
        row.update(gguf_correct=counts[0], awq_correct=counts[1], quality_total=total,
                   equal_work=match if type(match) is bool else None)
        result.append(row)
    return result


def _tpot(item):
    """Only show the estimate with its coverage. Never project individual stream timings."""
    total, missing = item.get("requests"), item.get("tpot_censored_requests")
    if type(total) is not int or total < 1 or type(missing) is not int or not 0 <= missing <= total:
        return {}
    if total == missing:
        return {"tpot_observed_requests": 0}
    median, p95 = number(item.get("tpot_median_ms")), number(item.get("tpot_p95_ms"))
    if not median or not p95 or p95 < median:
        return {}
    return {"tpot_observed_requests": total - missing, "tpot_median_ms": median, "tpot_p95_ms": p95}


def _paired_loads(verdict, protocol):
    """Read the runner's medians of paired ratios, never ratios of displayed medians."""
    repeats = protocol.get("repeats")
    gaps = protocol.get("gap_definition") == GAP_DEFINITION
    opponents = verdict.get("by_opponent") if isinstance(verdict, dict) else None
    if not isinstance(opponents, dict) or type(repeats) is not int or not 3 <= repeats <= 9:
        return []
    rows = []
    for engine in ("vllm", "llama_cpp"):
        opponent = opponents.get(engine)
        loads = opponent.get("by_concurrency") if isinstance(opponent, dict) else None
        if not isinstance(loads, dict) or len(loads) > 8:
            continue
        for width, load in loads.items():
            if (not re.fullmatch(r"[1-9][0-9]?", width) or int(width) > 64 or not isinstance(load, dict)
                    or load.get("status") not in ("qualifies", "does_not_qualify")
                    or load.get("paired_cells") != repeats or not isinstance(load.get("ratios"), dict)):
                continue
            row = {"opponent": engine, "concurrency": int(width)}
            reasons = load.get("strict_reasons")
            keys = ["throughput_ratio", "request_rate_ratio", "ttft_median_ratio", "ttft_p95_ratio"]
            if isinstance(reasons, list) and "tpot_unverified" not in reasons:
                keys.extend(("tpot_median_ratio", "tpot_p95_ratio"))
            if gaps and isinstance(reasons, list) and "gaps_unverified" not in reasons:
                keys.extend(("first_gap_p95_ratio", "max_gap_p95_ratio"))
            for key in keys:
                metric = load["ratios"].get(key)
                value = number(metric.get("median")) if isinstance(metric, dict) else None
                if value:
                    row[key] = value
            rows.append(row)
    return rows


def benchmark(path, expected_schema=None):
    try:
        with path.open("rb") as f:
            raw = f.read((4 << 20) + 1)
        if len(raw) > 4 << 20:
            raise ValueError("oversized")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise TypeError("invalid report")
        schema = data.get("schema")
        if schema not in ("ironmule.compare.v1", DEPLOYMENT_SCHEMA, PREFILL_SCHEMA) or (expected_schema and expected_schema != schema):
            raise ValueError("invalid schema")
        deployment = schema == DEPLOYMENT_SCHEMA
        prefill = schema == PREFILL_SCHEMA
        measured = deployment or prefill
        protocol = data.get("protocol")
        tpot = not measured and isinstance(protocol, dict) and protocol.get("tpot_definition") == TPOT_DEFINITION
        engine_key, engines = ("engine", ENGINES)
        stages, statuses = STAGES, STATUSES
        if measured:
            engine_key, engines = "deployment", PREFILL_ARMS if prefill else DEPLOYMENTS
            stages = DEPLOYMENT_STAGES
            statuses = {"preparing", "running", "measured", "incomplete"}
        if prefill:
            stages = stages | {"binding", "arm_unavailable"}
            statuses = statuses | {"partial", "error"}
        status = data.get("status")
        if status not in statuses:
            raise ValueError("invalid status")
        current = data.get("current") or {}
        runs = data.get("measurements" if measured else "runs", [])
        if not isinstance(current, dict) or not isinstance(runs, list):
            raise TypeError("invalid rows")
        rows = []
        for item in runs[-80:]:
            if not isinstance(item, dict):
                raise TypeError("invalid row")
            quality = item.get("quality")
            row = {k: number(item.get(k)) for k in ("repeat", "concurrency", "requests", "completion_tokens",
                                                     "tokens_per_second", "requests_per_second", "ttft_median_ms", "ttft_p95_ms")}
            row.update(engine=item.get(engine_key) if item.get(engine_key) in engines else None, quality=None)
            if tpot:
                row.update(_tpot(item))
            if isinstance(quality, dict):
                passed, total = (quality.get(k) for k in ("passed", "total"))
                if type(passed) is int and type(total) is int and 0 <= passed <= total and total > 0:
                    row["quality"] = {"passed": passed, "total": total}
            rows.append(row)
        operator = data.get("operator") or {}
        provider = {}
        if isinstance(operator, dict) and operator.get("provider") == "Runpod":
            provider = {"name": "Runpod", "phase": provider_event(current.get("phase")),
                        "event": provider_event(operator.get("last_remote_event")),
                        "updated_at": timestamp(operator.get("last_remote_event_at"))}
        verdict = data.get("verdict") or {}
        reasons = verdict.get("reasons") if isinstance(verdict, dict) else None
        failures = data.get("failures") or []
        failure = failures[-1] if isinstance(failures, list) and failures and isinstance(failures[-1], dict) else {}
        learning = data.get("learning") or {}
        device = label(data.get("device"))
        for arm in reversed(data.get("deployments" if measured else "arms") or []):
            identity = arm.get("identity") if isinstance(arm, dict) else None
            if isinstance(identity, dict) and (prefill or identity.get("device") == device) and label(identity.get("device_name")):
                device = label(identity["device_name"])
                break
        common = {"status": status, "stage": data.get("stage") if data.get("stage") in stages else None,
                "model": "Qwen3-32B" if measured else label(data.get("model")), "device": device,
                "updated_at": timestamp(data.get("updated_at")),
                "engine": current.get(engine_key) if current.get(engine_key) in engines else None,
                "repeat": number(current.get("repeat")), "concurrency": number(current.get("concurrency")),
                "runs": rows, "run_count": len(runs), "provider": provider}
        if prefill:
            if common["updated_at"] is None:
                common["updated_at"] = datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat()
            return {**common, "kind": "prefill"}
        if deployment:
            failure = data.get("failure") or {}
            failed_stage = failure.get("stage") if isinstance(failure, dict) else None
            return {**common, "kind": "deployment", "pairs": _deployment_pairs(data.get("pairs", [])),
                    "failed_stage": failed_stage if failed_stage in DEPLOYMENT_STAGES else None}
        if tpot:
            common["tpot_definition"] = TPOT_DEFINITION
            if status == "complete":
                common["paired_loads"] = _paired_loads(verdict, protocol)
        return {**common, "verdict": verdict.get("status") if isinstance(verdict, dict) and verdict.get("status") in VERDICTS else None,
                "reasons": [r for r in reasons if isinstance(r, str) and r in REASONS] if isinstance(reasons, list) else [],
                "failed_engine": failure.get("engine") if failure.get("engine") in ENGINES else None,
                "failed_stage": failure.get("stage") if failure.get("stage") in STAGES else None,
                "learning": learning.get("status") if isinstance(learning, dict) and learning.get("status") in LEARNING else None,
                "error_code": data.get("error_code") if data.get("error_code") in ERRORS else None}
    except FileNotFoundError:
        return {"status": "idle", "runs": [], "run_count": 0}
    except (OSError, TypeError, OverflowError, UnicodeError, ValueError, RecursionError):
        return {"status": "unavailable", "runs": [], "run_count": 0}



def admission_learning(value):
    """Project the worker's local trial state without prompts, identifiers or child errors."""
    if not isinstance(value, dict) or type(value.get("enabled")) is not bool:
        return None
    statuses = ("disabled", "waiting", "testing", "deferred", "qualified", "retained_incumbent", "withdrawn")
    reasons = ("unchanged_execution", "quality", "throughput_margin", "first_token_regression",
               "incomplete_holdout", "invalid_measurement")
    deferrals = ("another local trial is running", "candidate budgets already measured for this workload",
                 "current native engine differs from measured incumbent", "foreground work resumed",
                 "invalid local admission history", "local trial budget exhausted", "local trial unavailable",
                 "missing or unsupported native serving configuration", "no recurring concurrent admission workload",
                 "unreadable local admission history", "insufficient memory for isolated holdout", "incomplete_holdout",
                 "invalid_measurement")

    def counts(source, keys):
        return {key: source[key] for key in keys if type(source.get(key)) is int and 0 <= source[key] <= 2**31}

    result = {"enabled": value["enabled"], "status": value.get("status") if value.get("status") in statuses else None,
              **counts(value, ("observations", "rules", "remaining_cooldown_s", "budget_hits"))}
    last = value.get("last")
    if isinstance(last, dict):
        decision = counts(last, ("candidate_budget", "incumbent_budget"))
        if last.get("status") in statuses:
            decision["status"] = last["status"]
        if last.get("reason") in deferrals:
            decision["reason"] = last["reason"]
        if isinstance(last.get("reasons"), list):
            decision["reasons"] = [reason for reason in reasons if reason in last["reasons"]]
        proposal = last.get("proposal")
        if isinstance(proposal, dict) and proposal.get("method") in ("initial_cut", "linucb"):
            decision["proposal"] = {"method": proposal["method"], **counts(proposal, ("observations",))}
        target = last.get("selection")
        if isinstance(target, dict) and target.get("focus") == "admission":
            decision["selection"] = counts(target, ("concurrency", "max_tokens", "samples"))
        if decision:
            result["last"] = decision
    return result


def placement_learning(value, devices):
    """Expose routing progress without local device identifiers, trace paths or worker errors."""
    phases = ("paused", "waiting_for_idle", "waiting_for_spare_capacity", "waiting_for_refresh",
              "recalibrating", "measuring", "training", "qualified", "reference",
              "reference_after_failed_measurements", "withdrawn_after_latency_drift", "withdrawn_after_worker_failure")
    if not isinstance(value, dict) or value.get("phase") not in phases:
        return None
    methods = ("shortest_queue", "latency_model", "reward_policy")
    result = {"phase": value["phase"], "probing": value.get("probing") is True,
              "method": value.get("method") if value.get("method") in methods else None}
    for key in ("paired_trials", "target_trials", "remaining_idle_seconds", "interruptions"):
        if (reading := number(value.get(key))) is not None:
            result[key] = reading
    last = value.get("last_decision")
    if isinstance(last, dict) and isinstance(last.get("worker"), str) and isinstance(devices, list):
        for i, worker in enumerate(devices, start=1):
            if isinstance(worker, dict) and worker.get("placement_target") == last["worker"]:
                kind = worker.get("device")
                result["last_worker"] = f"{kind.upper()} {i}" if kind in ("cpu", "gpu") else f"Worker {i}"
                if last.get("reason") in (*methods, "preferred_worker_full"):
                    result["last_reason"] = last["reason"]
                break
    return result


def _span(sample):
    pair = sample.get("_span_ns")
    if (isinstance(pair, tuple) and len(pair) == 2 and all(type(t) is int and abs(t) < 2**64 for t in pair)
            and pair[0] < pair[1]):
        return pair
    return None


def _window(rows):
    """Union of successful foreground lifetimes. Queued time counts, idle gaps do not.

    Stages are per-request means, never an attribution of CPU or GPU busy time.
    Raw clock readings stay in this process. Never infer spans from wall-clock times.
    """
    events, firsts, tokens = [], [], 0
    phases = ("queue_ms", "dispatch_to_first_ms", "first_to_end_ms")
    for row in rows:
        span = _span(row)
        count = row.get("completion_tokens")
        if not span or type(count) is not int or not 0 < count <= 2**31:
            return None
        begin, end = span
        queue, dispatch, finish, first = (number(row.get(k)) for k in (*phases, "ttft_ms"))
        if (None in (queue, dispatch, finish, first)
                or not math.isclose(queue + dispatch, first, abs_tol=1e-6, rel_tol=1e-12)
                or not math.isclose(first + finish, (end - begin) / 1e6, abs_tol=1e-6, rel_tol=1e-12)):
            return None
        firsts.append(first)
        tokens += count
        events.extend(((begin, 1), (end, -1)))
    if not events:
        return None
    events.sort()  # half-open intervals: finish before admitting at the same instant
    previous = events[0][0]
    depth = peak = active = 0
    for when, change in events:
        if depth:
            active += when - previous
        depth += change
        peak = max(peak, depth)
        previous = when
    elapsed = events[-1][0] - events[0][0]
    return {"requests": len(rows), "completion_tokens": tokens, "peak_outstanding": peak,
            "active_ms": active / 1e6, "elapsed_ms": elapsed / 1e6,
            "active_tokens_per_second": tokens * 1e9 / active,
            "elapsed_tokens_per_second": tokens * 1e9 / elapsed,
            "ttft_median_ms": statistics.median(firsts),
            "ttft_p95_ms": sorted(firsts)[math.ceil(.95 * len(firsts)) - 1],
            "mean_ms": {k.removesuffix("_ms"): statistics.fmean(row[k] for row in rows) for k in phases}}


def _history(shards):
    rows = []
    for shard in shards:
        read = getattr(shard, "_recent_completions", None) or getattr(shard, "live_samples", None)
        if read:
            rows.extend(read())
    # All local workers use this process's monotonic clock. Older sample providers
    # still support a history table but have no reliable overlap information.
    if all(_span(row) for row in rows):
        rows.sort(key=lambda s: s["_span_ns"][1])
        return rows[-32:], _window(rows[-32:])
    rows.sort(key=lambda s: number(s.get("at")) or 0)
    return rows[-32:], None


def _local_learning(service, summary):
    """Keep replay data, policy IDs, model paths and free-form reasons off the monitor."""
    read = getattr(getattr(service, "learning", None), "monitor_progress", None)
    state = read() if callable(read) else summary
    if not isinstance(state, dict) or state.get("mode") not in ("active", "paused", "unavailable", "evaluating"):
        return None
    result = {"mode": state["mode"]}
    if result["mode"] == "unavailable":
        if state.get("blocker") in ("joining", "capacity", "worker_identity", "library_missing", "library_invalid",
                                    "review_state", "superseded", "startup"):
            result["blocker"] = state["blocker"]
        return result
    if state.get("started_from") in ("new", "restored", "reset"):
        result["started_from"] = state["started_from"]
    for key in ("save_error", "journal_error", "review_error", "waiting_for_observation"):
        if type(state.get(key)) is bool:
            result[key] = state[key]
    if state.get("strategy") in ("reference", "learned", "canary", "frozen"):
        result["strategy"] = state["strategy"]
    if state.get("candidate") in ("qualifying", "qualified", "rejected", "aborted"):
        result["candidate"] = state["candidate"]
    for key in ("transitions", "triplets", "triplets_needed", "promotions", "withdrawals", "dream_steps_hour"):
        if type(state.get(key)) is int and 0 <= state[key] < 2**53:
            result[key] = state[key]
    if state.get("dream") in ("not run since start", "dreaming disabled", "no experience yet", "paused for demand",
                              "hourly budget exhausted", "waiting for new experience", "paced over the hour",
                              "model too uncertain", "no state with enough real support", "time slice exhausted", "dreaming"):
        result["dream"] = state["dream"]
    return result


def _width_view(agent: dict):
    if not agent:
        return None
    result = {}
    if agent.get("context") in ("serving", "switching", "restoring", "recovering", "trial", "unavailable"):
        result["context"] = agent["context"]
    if agent.get("persistence") in ("new", "disabled", "restored", "traffic_only", "rejected"):
        result["persistence"] = agent["persistence"]
    if type(agent.get("save_error")) is bool:
        result["save_error"] = agent["save_error"]
    if type(agent.get("requests")) is int and 0 <= agent["requests"] < 2**53:
        result["requests"] = agent["requests"]
    return result or None


def runtime(service):
    if service is None:
        return {"status": "detached", "samples": []}
    health = service.health()
    active, queued = [number(health.get(k)) for k in ("active_requests", "queued_requests")]
    ready = health.get("ready") is True
    state = ("running" if active or queued else "idle") if ready else "not_ready"
    agent = (health.get("ggml") or {}).get("agent") or {}
    if not isinstance(agent, dict):
        agent = {}
    decisions = []
    recent = agent.get("last_decisions")
    for entry in recent[-5:] if isinstance(recent, list) else ():
        if isinstance(entry, dict) and entry.get("action") in ("switch", "stay", "revert", "watch", "keep", "rebuild_failed"):
            dest = entry.get("fallback" if entry["action"] == "rebuild_failed" else "to")
            decisions.append({"at": number(entry.get("at")), "action": entry["action"],
                              "to": dest if isinstance(dest, str) and CONFIG.fullmatch(dest) else None})
    serving = agent.get("serving")
    shards = getattr(service, "shards", [service])
    # A configured policy limit can be larger than the actual worker. The
    # maximum legal group size is separate from the last observed peak.
    capacity = getattr(shards[0], "_batch_capacity", None) if ready and len(shards) == 1 else None
    group = capacity() if callable(capacity) else None
    history, window = _history(shards)
    samples = [{k: number(s.get(k)) for k in ("at", "completion_tokens", "tokens_per_second", "ttft_ms",
                                              "prompt_tokens", "queue_ms", "dispatch_to_first_ms", "first_to_end_ms")}
               for s in history]
    group_agent = health.get("agent") or {}
    schedule = health.get("schedule") or {}
    ggml = health.get("ggml") or {}
    gate = (ggml.get("gate") or {}).get("passes")
    selection = ggml.get("width_selection")
    return {"status": state, "model": label(health.get("loaded_model")), "engine": label(health.get("execution")),
            "backend": label(health.get("backend")), "device": label(health.get("device")),
            "active": active, "queued": queued, "completed": number(health.get("completed_requests")),
            "failed": number(health.get("failed_requests")), "samples": samples, "window": window, "decisions": decisions,
            "config": serving if isinstance(serving, str) and CONFIG.fullmatch(serving) else label(group_agent.get("serving")),
            "width_agent": _width_view(agent),
            "width_selection": WIDTH_SELECTION.get(selection) if isinstance(selection, str) else None,
            "planner": group_agent.get("planner") if group_agent.get("planner") in ("idle", "running") else None,
            "schedule_width": number(schedule.get("max_width")),
            "group_capacity": group if type(group) is int and 1 <= group <= 32 else None,
            "schedule_order": schedule.get("order") if schedule.get("order") in ("fifo", "sjf") else None,
            "workers": len(shards), "live_windows": number(agent.get("live_windows")),
            "decision_us": number(group_agent.get("decision_us")), "gate": gate if type(gate) is bool else None,
            "learning": _local_learning(service, health.get("learning")),
            "admission_learning": admission_learning(ggml.get("admission_learning")),
            "placement": placement_learning(health.get("placement"), health.get("devices"))}


def snapshot(service: Any, path: Path):
    return {"schema": "ironmule.live.v1", "observed_at": time.time(), "runtime": runtime(service),
            "benchmark": benchmark(path)}


def main():
    from .http_server import create_server
    from .state import ProductStore

    parser = argparse.ArgumentParser(description="Watch benchmark progress on a local read-only dashboard.")
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--progress", type=Path, help="path to a serving comparison or prefill trial progress file")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()
    path = (args.progress or os.environ.get("IRONMULE_BENCH_PROGRESS")
            or ProductStore(args.state_dir).root / "benchmark-progress.json")
    with create_server(None, port=args.port, progress=path) as server:
        print(f"http://127.0.0.1:{server.server_port}/live", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
