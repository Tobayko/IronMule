"""Paired local HTTP comparison of the autonomous IronMule server, llama-server and vLLM."""
from __future__ import annotations

import argparse
import fcntl
import http.client
import json
import math
import os
import platform
import re
import secrets
import statistics
import sys
import time
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from . import compare_stress
from .state import ProductStore, _atomic_write

ENGINES = ("ironmule", "llama_cpp", "vllm")
PROTOCOL = "chat-gguf-v1"
TTFT_DEFINITION = "first_non_whitespace_content"
TPOT_DEFINITION = "visible_span_per_completion_token_after_first"
GAP_DEFINITION = "non_whitespace_sse_intervals"
WARMUP = "Write two sentences describing how to read a map."


class Unverified(ValueError):
    """The arms cannot support a controlled comparison."""


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def conversation(text):
    return [{"role": "user", "content": text}]


def performance_prompts(seed, width, count):
    """A balanced mix of short and document requests; paired arms see identical messages."""
    import random

    rng = random.Random(seed * 997 + width)
    topics = ("bridge inspection", "tree survey", "railway schedule", "weather station")
    prompts = []
    for index in range(count):
        key = rng.randrange(10000, 99999)
        topic = topics[index % len(topics)]
        if index % 2:
            records = " ".join(f"Site {key + j} measured {rng.randrange(20, 80)} units." for j in range(32))
            prompt = f"Field notes on {topic}. {records} Summarize the variation in four complete sentences."
        else:
            prompt = f"Assignment {key}. Describe the work involved in a {topic} in four complete sentences."
        prompts.append(prompt)
    return prompts


def _workload_seed(seed, repeat, width):
    return seed + repeat * 1009 + width


def _holdout(seed, stress):
    from ironmule.factual_gate import cases

    return cases(seed) + (compare_stress.extra_cases(seed) if stress else ())


def workloads(args, repeat):
    stress = getattr(args, "stress", False)
    timed = compare_stress.timed_prompts if stress else performance_prompts
    data = {}
    for width in args.concurrency:
        seed = _workload_seed(args.seed, repeat, width)
        perf = timed(seed, width, max(width, args.requests))
        quality = _holdout(seed, stress)
        data[width] = (perf, quality)
    return data


def remaining(deadline):
    value = deadline - time.monotonic()
    if value <= 0:
        raise TimeoutError("comparison budget exhausted")
    return value


def stream(engine, server, prompt, limit, deadline, *, request_id=None, on_first_visible=None):
    """Require successful OpenAI SSE termination and server-generated token counts in each arm."""
    parsed = urllib.parse.urlsplit(server["base_url"])
    if parsed.scheme != "http" or parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("comparison launch must provide a local HTTP endpoint")
    messages = conversation(prompt) if isinstance(prompt, str) else prompt
    body = {"model": server["model_id"], "messages": messages, "stream": True,
            "max_tokens": limit, "temperature": 0, "top_p": 1}
    if engine != "ironmule":  # IronMule always includes usage in the final streaming event.
        body["stream_options"] = {"include_usage": True}
    if engine == "vllm":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    started = time.perf_counter()
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=min(remaining(deadline), 120))
    first = first_visible = last_visible = usage = finish = None
    first_gap = max_gap = None
    hidden_reasoning = False
    pieces = []
    try:
        conn.connect()
        connected_socket = conn.sock  # HTTPConnection drops its own reference on Connection: close.
        headers = {"Content-Type": "application/json"}
        if request_id is not None:
            headers["X-Request-Id"] = request_id
        conn.request("POST", parsed.path.rstrip("/") + "/v1/chat/completions", json.dumps(body), headers)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{engine} chat endpoint returned HTTP {response.status}: {response.read(500)!r}")
        while True:
            connected_socket.settimeout(min(remaining(deadline), 120))
            raw = response.readline(1 << 20)
            if not raw:
                raise RuntimeError(f"{engine} stream ended without [DONE]")
            if len(raw) >= 1 << 20:
                raise RuntimeError("oversized SSE line")
            line = raw.strip()
            if line == b"data: [DONE]":
                break
            if line.startswith(b"data:"):
                received = time.perf_counter() - started
                chunk = json.loads(line[5:])
                if chunk.get("error"):
                    raise RuntimeError(f"{engine} returned a stream error")
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta", {})
                    if delta.get("reasoning_content") or delta.get("reasoning"):
                        hidden_reasoning = True
                    text = delta.get("content") or ""
                    if text:
                        if first is None:
                            first = received
                        if text.strip() and received != last_visible:
                            if last_visible is not None:
                                gap = 1000 * (received - last_visible)
                                if first_gap is None:
                                    first_gap = gap
                                max_gap = max(max_gap or 0., gap)
                            last_visible = received
                            if first_visible is None:
                                first_visible = received
                                if on_first_visible is not None:
                                    on_first_visible()
                        pieces.append(text)
                    finish = choice.get("finish_reason") or finish
        if finish not in ("stop", "length") or first is None or not usage:
            raise RuntimeError(f"{engine} did not return visible content, finish reason and usage")
        n, p = usage.get("completion_tokens"), usage.get("prompt_tokens")
        if type(n) is not int or not 0 < n <= limit or type(p) is not int or p <= 0:
            raise RuntimeError(f"{engine} returned invalid token counts")
        # A buffered answer can have many tokens in one SSE event. Its cadence is unknown.
        span = None
        if n > 1 and not hidden_reasoning and first_visible is not None and last_visible > first_visible:
            span = 1000 * (last_visible - first_visible)
        return {"text": "".join(pieces), "tokens": n, "prompt_tokens": p, "ttft_ms": 1000 * first,
                "visible_span_ms": span,
                "first_gap_ms": first_gap if span else None, "max_gap_ms": max_gap if span else None,
                "visible_ttft_ms": None if first_visible is None else 1000 * first_visible, "finish_reason": finish}
    finally:
        conn.close()


def batch(engine, server, prompts, width, limit, deadline, *, request_id_prefix=None):
    started = time.perf_counter()
    pool = ThreadPoolExecutor(max_workers=width)
    try:
        futures = []
        for index, prompt in enumerate(prompts):
            options = {} if request_id_prefix is None else {"request_id": f"{request_id_prefix}-{index}"}
            futures.append(pool.submit(stream, engine, server, prompt, limit, deadline, **options))
        rows = [future.result(timeout=remaining(deadline)) for future in futures]
    except BaseException:
        # Return to the server context immediately. Its cleanup closes in-flight
        # requests and releases the GPU; queued requests must never launch afterwards.
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    return rows, time.perf_counter() - started


def _tpot_metrics(spans, generation):
    """Request-weighted delivery times. Completion counts come from usage, never the number of SSE events."""
    samples = [span / (n - 1) if type(span) in (int, float) and 0 < span < math.inf and n > 1 else None
               for span, (n, _) in zip(spans, generation, strict=True)]
    measured = sorted(x for x in samples if x is not None)
    return {"tpot_ms": samples, "tpot_censored_requests": len(samples) - len(measured),
            "tpot_median_ms": statistics.median(measured) if measured else None,
            "tpot_p95_ms": measured[math.ceil(.95 * len(measured)) - 1] if measured else None}


def _gap_metrics(first, longest, spans):
    """Keep the wait after the first visible event distinct from the worst pause anywhere in the stream."""
    # If the longest pause is longer than the first, the two intervals are disjoint.
    valid = [(a, b) for a, b, span in zip(first, longest, spans, strict=True)
             if all(type(t) in (float, int) for t in (a, b, span)) and 0 < a <= b <= span < math.inf
             and (a == b or a + b <= span or math.isclose(a + b, span))]
    index = math.ceil(.95 * len(valid)) - 1
    return {"gaps_censored_requests": len(first) - len(valid),
            "first_gap_p95_ms": sorted(a for a, _ in valid)[index] if valid else None,
            "max_gap_p95_ms": sorted(b for _, b in valid)[index] if valid else None}


def performance_metrics(rows, elapsed, *, visible_only=False):
    """Keep the original first-content definition for existing standalone lab protocols."""
    tokens = sum(row["tokens"] for row in rows)
    if visible_only and any(row.get("visible_ttft_ms") is None for row in rows):
        raise Unverified("timed response had no visible text")
    firsts = sorted(row["visible_ttft_ms" if visible_only else "ttft_ms"] for row in rows)
    metrics = {"requests": len(rows), "completion_tokens": tokens, "tokens_per_second": tokens / elapsed,
               "requests_per_second": len(rows) / elapsed, "wall_s": elapsed,
               "generation": [[r["tokens"], r["finish_reason"]] for r in rows],
               "performance_prompt_tokens": [r["prompt_tokens"] for r in rows],
               "ttft_median_ms": statistics.median(firsts), "ttft_p95_ms": firsts[math.ceil(.95 * len(firsts)) - 1]}
    if visible_only:
        spans = [r.get("visible_span_ms") for r in rows]
        first = [r.get("first_gap_ms") for r in rows]
        longest = [r.get("max_gap_ms") for r in rows]
        metrics.update(visible_span_ms=spans, **_tpot_metrics(spans, metrics["generation"]),
                       first_gap_ms=first, max_gap_ms=longest, **_gap_metrics(first, longest, spans))
    return metrics


def _complete_tpot(row):
    """Do not compare different subsets of requests, even when both arms lost the same number."""
    spans, generation = row.get("visible_span_ms"), row["generation"]
    if not isinstance(spans, list) or not spans or len(spans) != len(generation):
        return False
    if any(not isinstance(item, list) or len(item) != 2 or type(item[0]) is not int or item[0] <= 1
           for item in generation):
        return False
    expected = _tpot_metrics(spans, generation)
    return (not expected["tpot_censored_requests"]
            and max(spans) <= 1000 * row.get("wall_s", math.inf)
            and type(row.get("tpot_censored_requests")) is int
            and isinstance(row.get("tpot_ms"), list) and all(type(t) in (int, float) for t in row["tpot_ms"])
            and all(type(row.get(key)) in (int, float) and 0 < row[key] < math.inf
                    for key in ("tpot_median_ms", "tpot_p95_ms"))
            and all(row.get(key) == value for key, value in expected.items()))


def _complete_gaps(row):
    first, longest, spans = (row.get(k) for k in ("first_gap_ms", "max_gap_ms", "visible_span_ms"))
    if not all(isinstance(v, list) and v and len(v) == len(row["generation"]) for v in (first, longest, spans)):
        return False
    expected = _gap_metrics(first, longest, spans)
    return (not expected["gaps_censored_requests"]
            and all(type(row.get(k)) is type(v) and row[k] == v for k, v in expected.items()))


def check_usage(prompts, rows, token_counts):
    for index, (prompt, row) in enumerate(zip(prompts, rows, strict=True)):
        if token_counts[prompt] != row["prompt_tokens"]:
            raise Unverified(f"served prompt {index} used {row['prompt_tokens']} tokens, "
                             f"but token verification expected {token_counts[prompt]}")


def _valid_measurement(row, protocol):
    if type(row.get("repeat")) is not int or type(row.get("concurrency")) is not int:
        return False
    # Removing a field from a saved comparison must not opt out of recomputing its rates or holdout.
    if "id" in protocol and any(type(protocol.get(k)) is not int for k in ("requests", "seed", "max_tokens")):
        return False
    fields = ["tokens_per_second", "requests_per_second", "ttft_p95_ms"]
    if "ttft_definition" in protocol or "ttft_median_ms" in row:
        fields.append("ttft_median_ms")
    for field in fields:
        value = row.get(field)
        if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
            return False
    if "ttft_median_ms" in row and row["ttft_median_ms"] > row["ttft_p95_ms"]:
        return False
    quality = row["quality"]
    if not isinstance(quality, dict):
        return False
    answers = quality.get("answers")
    if "requests" in protocol:
        expected = max(row["concurrency"], protocol["requests"])
        generation, prompts = row.get("generation"), row.get("performance_prompt_tokens")
        if (type(row.get("requests")) is not int or row["requests"] != expected
                or not isinstance(generation, list) or len(generation) != expected
                or not isinstance(prompts, list) or len(prompts) != expected
                or any(type(n) is not int or n <= 0 for n in prompts)
                or any(not isinstance(item, list) or len(item) != 2 or type(item[0]) is not int
                       or not 1 <= item[0] <= protocol.get("max_tokens", 2048) or item[1] not in ("stop", "length")
                       for item in generation)):
            return False
        # JSON round-trips the same floats. A tolerance here can move a loss across the 3% threshold.
        elapsed, tokens = row.get("wall_s"), sum(item[0] for item in generation)
        if (type(elapsed) not in (int, float) or not 0 < elapsed < math.inf or row["ttft_p95_ms"] > 1000 * elapsed
                or type(row.get("completion_tokens")) is not int or row["completion_tokens"] != tokens
                or tokens / elapsed != row["tokens_per_second"] or expected / elapsed != row["requests_per_second"]):
            return False
    if "seed" in protocol:
        seed = _workload_seed(protocol["seed"], row["repeat"], row["concurrency"])
        keys = {q.key for q in _holdout(seed, protocol.get("id") == compare_stress.PROTOCOL)}
        counts = quality.get("prompt_tokens")
        if (not isinstance(answers, dict) or answers.keys() != keys or not isinstance(counts, list)
                or len(counts) != len(keys) or any(type(n) is not int or n <= 0 for n in counts)):
            return False
    return (isinstance(answers, dict) and bool(answers)
            and all(type(v) is bool for v in answers.values())
            and quality.get("total", len(answers)) == len(answers)
            and quality.get("passed", sum(answers.values())) == sum(answers.values())
            and bool(quality.get("prompt_tokens")) and bool(row.get("performance_prompt_tokens"))
            and bool(row.get("generation")))


def _sha256(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _repeatable_binding(identity):
    """Keep admission tied to the planned bytes, independently of timing."""
    from ironmule.w4_memory import GIB, repeatable_capacity

    try:
        native = identity["ggml"]
        memory = identity["w4_memory"]
        frozen = memory["capacity"]
        plan = memory["proposed"]
        observed = frozen["observed_bucket"]
        limit = repeatable_capacity(observed, plan["total"])
        copies = memory["repacked_bytes_at_start"]
        if (frozen["policy"] != "repeatable" or observed % GIB
                or limit != frozen["ceiling"] or limit != plan["free_bucket"]
                or memory["mode"] != plan["mode"] or memory["mode"] not in ("bounded", "partial", "full")
                or type(copies) is not int or copies <= 0 or copies != plan["repack"]
                or not all(_sha256(native[k]) for k in ("w4_table_sha256", "kg_sha256", "implementation"))
                or not native["machine"] or not 0 < native["seqs"] <= plan["width_limit"]):
            raise ValueError
        return plan, copies, native["seqs"]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise Unverified("repeatable W4 capacity was not verified after warmup") from exc


def check_restarts(arms):
    """Reject mixed native code before timing a different arm.

    Warmup may choose a new mask using the same measurement policy. A
    replacement program, W4 dispatch table or host needs a new study.
    """
    required = os.environ.get("IRONMULE_W4_MEMORY") == "repeatable"
    first = None
    for arm in arms:
        identity = arm["identity"]
        if identity.get("engine", arm.get("engine")) != "ironmule":
            continue
        native = identity.get("ggml") or {}
        signature = tuple(native.get(k) for k in (
            "machine", "implementation", "engine_version", "kg_sha256", "w4_table_sha256"))
        if required or "capacity" in (identity.get("w4_memory") or {}):
            signature += _repeatable_binding(identity)
        if first is not None and first != signature:
            raise Unverified("IronMule implementation or W4 capacity changed at restart")
        first = signature
    if required and first is None:
        raise Unverified("repeatable W4 requires verified IronMule warmup")


def _bound_arm(report, arm):
    """Recheck the launcher's device and artifact checks across engines on saved reports."""
    identity, artifacts, device = arm.get("identity"), report.get("artifacts"), report.get("device")
    if type(arm.get("repeat")) is not int or not isinstance(identity, dict) or not isinstance(artifacts, dict):
        return False
    if not isinstance(device, str) or not device or identity.get("device") != device or not identity.get("version"):
        return False
    if arm["engine"] == "ironmule" and identity.get("autonomous") is not True:
        return False
    if arm["engine"] == "ironmule":
        memory = identity.get("w4_memory")
        if memory is not None and not isinstance(memory, dict):
            return False
        if memory is not None and "capacity" in memory:
            try:
                _repeatable_binding(identity)
            except Unverified:
                return False
    return (all(isinstance(identity.get(k, {}), dict) for k in ("ggml", "identity"))
            and all(_sha256(artifacts.get(k)) and identity.get(k) == artifacts[k]
                    for k in ("gguf_sha256", "tokenizer_sha256")))


def _classify(flags):
    incomplete = {"failed_arm", "missing_arm", "insufficient_repeats_or_loads", "served_prompt_lengths_differ",
                  "invalid_measurement", "duplicate_measurement", "comparison_interrupted", "identity_unverified",
                  "prompt_ids_unmatched", "stock_provenance_unverified", "unverified_device_placement",
                  "generated_lengths_or_stops_differ", "nondefault_vllm_configuration"}
    if flags & incomplete or any(f.startswith("mixed_") for f in flags):
        return "incomplete"
    return "does_not_qualify" if flags else "qualifies"


def _load_summary(rows, protocol, flags):
    """Use paired ratios. A good median cannot rescue a single losing or missing round."""
    flags = flags.union(reason for row in rows for reason in row["reasons"])
    if len(rows) != protocol["repeats"]:
        flags.add("missing_arm")
    status = _classify(flags)
    metrics = {}
    for key in ("throughput_ratio", "request_rate_ratio", "ttft_median_ratio", "ttft_p95_ratio",
                "tpot_median_ratio", "tpot_p95_ratio", "first_gap_p95_ratio", "max_gap_p95_ratio"):
        values = [r[key] for r in rows if r[key] is not None]
        if values and len(values) == len(rows):
            metrics[key] = {"min": min(values), "median": statistics.median(values), "max": max(values)}
    strict = set(flags)
    if protocol.get("ttft_definition") != TTFT_DEFINITION:
        strict.add("visible_first_token_unverified")
    if any(row["request_rate_ratio"] <= 1 for row in rows):
        strict.add("request_rate_not_higher")
    if any(row["ttft_p95_ratio"] >= 1 for row in rows):
        strict.add("p95_first_token_not_lower")
    if any(row["ttft_median_ratio"] is None or row["ttft_median_ratio"] >= 1 for row in rows):
        strict.add("median_first_token_not_lower")
    if any(row["tpot_median_ratio"] is None for row in rows):
        strict.add("tpot_unverified")
    if any(row["tpot_median_ratio"] is not None and row["tpot_median_ratio"] >= 1 for row in rows):
        strict.add("median_tpot_not_lower")
    if any(row["tpot_p95_ratio"] is not None and row["tpot_p95_ratio"] >= 1 for row in rows):
        strict.add("p95_tpot_not_lower")
    if any(row["first_gap_p95_ratio"] is None for row in rows):
        strict.add("gaps_unverified")
    for metric in ("first_gap", "max_gap"):
        if any(r[f"{metric}_p95_ratio"] is not None and r[f"{metric}_p95_ratio"] >= 1 for r in rows):
            strict.add(f"p95_{metric}_not_lower")
    return {"status": status, "reasons": sorted(flags), "paired_cells": len(rows),
            "faster_on_all_metrics": not strict, "strict_reasons": sorted(strict), "ratios": metrics,
            "lost_answers": sum(len(r["lost_answers"]) for r in rows),
            "correct_reference_answers": sum(r["correct_reference_answers"] for r in rows)}


def evaluate(report):
    protocol = report["protocol"]
    controlled = "id" in protocol or report.get("schema") == "ironmule.compare.v1"
    categories = ("facts", "arithmetic", "extraction")
    if protocol.get("id") == compare_stress.PROTOCOL:
        categories += compare_stress.CATEGORIES
    vllm_mode = protocol.get("vllm_mode") if controlled else protocol.get("vllm_mode", "default")
    runs = {(r["engine"], r["repeat"], r["concurrency"]): r for r in report["runs"]}
    arms = {(a["engine"], a["repeat"]): a for a in report.get("arms", [])}
    engines = protocol["engines"]
    checks, reasons = [], set()
    issues = {(engine, width): set() for engine in engines[1:] for width in protocol["concurrency"]}
    if len(runs) != len(report["runs"]) or len(arms) != len(report.get("arms", [])):
        reasons.add("duplicate_measurement")
    if report.get("failures"):
        reasons.add("failed_arm")
    if protocol["repeats"] < 3 or len(set(protocol["concurrency"])) < 2:
        reasons.add("insufficient_repeats_or_loads")
    if report.get("status") == "timeout" or (report.get("status") == "error" and (
            report.get("stage") != "finished" or not report.get("failures"))):
        reasons.add("comparison_interrupted")
    if len(engines) < 2:
        reasons.add("missing_arm")
    for rep in range(protocol["repeats"]):
        for width in protocol["concurrency"]:
            tested = runs.get(("ironmule", rep, width))
            for engine in engines[1:]:
                reference = runs.get((engine, rep, width))
                if not tested or not reference or not tested.get("quality") or not reference.get("quality"):
                    issues[engine, width].add("missing_arm")
                    continue
                if not all(_valid_measurement(r, protocol) for r in (tested, reference)):
                    issues[engine, width].add("invalid_measurement")
                    continue
                ratio = tested["tokens_per_second"] / reference["tokens_per_second"]
                latency = tested["ttft_p95_ms"] / reference["ttft_p95_ms"]
                median = (tested["ttft_median_ms"] / reference["ttft_median_ms"]
                          if "ttft_median_ms" in tested and "ttft_median_ms" in reference else None)
                rate = tested["requests_per_second"] / reference["requests_per_second"]
                tpot_median = tpot_p95 = None
                first_gap = max_gap = None
                if (protocol.get("tpot_definition") == TPOT_DEFINITION
                        and tested["generation"] == reference["generation"]
                        and _complete_tpot(tested) and _complete_tpot(reference)):
                    tpot_median = tested["tpot_median_ms"] / reference["tpot_median_ms"]
                    tpot_p95 = tested["tpot_p95_ms"] / reference["tpot_p95_ms"]
                if (protocol.get("gap_definition") == GAP_DEFINITION
                        and tested["generation"] == reference["generation"]
                        and _complete_gaps(tested) and _complete_gaps(reference)):
                    first_gap = tested["first_gap_p95_ms"] / reference["first_gap_p95_ms"]
                    max_gap = tested["max_gap_p95_ms"] / reference["max_gap_p95_ms"]
                scores, control = tested["quality"]["answers"], reference["quality"]["answers"]
                lost = [k for k in control if control[k] and not scores.get(k)]
                reasons_here = []
                candidate_identity = arms.get(("ironmule", rep), {})
                opponent_identity = arms.get((engine, rep), {})
                if controlled and (protocol.get("id") not in (PROTOCOL, compare_stress.PROTOCOL) or not all(
                        _bound_arm(report, a) for a in (candidate_identity, opponent_identity))):
                    issues[engine, width].add("identity_unverified")
                    continue
                proofs = [arm.get("tokenization", {}) for arm in (candidate_identity, opponent_identity)]
                if (any(not isinstance(p, dict) or p.get("verified", not controlled) is not True
                        or not _sha256(p.get("digest")) for p in proofs) or proofs[0]["digest"] != proofs[1]["digest"]):
                    reasons_here.append("prompt_ids_unmatched")
                if not all(a.get("identity", {}).get("placement_verified") is True
                           for a in (candidate_identity, opponent_identity)):
                    reasons_here.append("unverified_device_placement")
                if engine == "llama_cpp" and opponent_identity.get("identity", {}).get("baseline_stock") is not True:
                    reasons_here.append("stock_provenance_unverified")
                if engine == "vllm" and vllm_mode != "default":
                    reasons_here.append("nondefault_vllm_configuration")
                if tested["generation"] != reference["generation"]:
                    reasons_here.append("generated_lengths_or_stops_differ")
                if ratio < 1.03:
                    reasons_here.append("throughput_margin")
                if latency > 1:
                    reasons_here.append("first_token_regressed")
                if tested["requests_per_second"] < reference["requests_per_second"]:
                    reasons_here.append("request_rate_regressed")
                if lost or scores.keys() != control.keys():
                    reasons_here.append("quality_regressed")
                if not all(any(v for k, v in control.items() if f":{category}-" in k)
                           for category in categories):
                    reasons_here.append("uninformative_quality_reference")
                if tested["performance_prompt_tokens"] != reference["performance_prompt_tokens"] or (
                        tested["quality"]["prompt_tokens"] != reference["quality"]["prompt_tokens"]):
                    reasons_here.append("served_prompt_lengths_differ")
                native = (candidate_identity.get("identity", {}).get("ggml") or {}).get("implementation")
                checks.append({"opponent": engine, "repeat": rep, "concurrency": width, "throughput_ratio": ratio,
                               "ironmule_implementation": native, "request_rate_ratio": rate,
                               "tpot_median_ratio": tpot_median, "tpot_p95_ratio": tpot_p95,
                               "first_gap_p95_ratio": first_gap, "max_gap_p95_ratio": max_gap,
                               "ttft_median_ratio": median, "correct_reference_answers": sum(control.values()),
                               "ttft_p95_ratio": latency, "lost_answers": lost, "reasons": reasons_here})
    def changed_runtime(engine):
        versions = set()
        for (name, _), arm in arms.items():
            if name != engine:
                continue
            server = arm.get("identity")
            if controlled and not _bound_arm(report, arm):
                continue
            native = server.get("ggml") or {}
            stock = server.get("identity") or {}
            # The native machine key fingerprints the backend DSOs and provider. Learned plans may evolve.
            signature = [server.get(key) for key in ("version", "device", "gguf_sha256", "tokenizer_sha256")]
            if engine == "ironmule":
                signature += [native.get(key) for key in ("implementation", "machine", "engine_version", "kg_sha256",
                                                       "w4_table_sha256")]
                if "capacity" in (server.get("w4_memory") or {}):
                    signature += list(_repeatable_binding(server))
            elif engine == "llama_cpp":
                signature += [stock.get(key) for key in ("executable_sha256", "library_sha256", "verified_upstream_commit")]
            versions.add(json.dumps(signature, sort_keys=True))
        return len(versions) > 1

    changed = {name for name in engines if changed_runtime(name)}
    reasons.update(f"mixed_{name}_implementations" for name in changed)

    by_opponent = {}
    for engine in engines[1:]:
        rows = [row for row in checks if row["opponent"] == engine]
        flags = reasons.intersection({"insufficient_repeats_or_loads", "duplicate_measurement", "comparison_interrupted"})
        flags.update(f"mixed_{name}_implementations" for name in changed if name in ("ironmule", engine))
        if any(f["engine"] in ("ironmule", engine) for f in report.get("failures", [])):
            flags.add("failed_arm")
        loads = {str(width): _load_summary([row for row in rows if row["concurrency"] == width],
                                           protocol, flags | issues[engine, width])
                 for width in protocol["concurrency"]}
        flags.update(reason for load in loads.values() for reason in load["reasons"])
        reasons.update(flags)
        by_opponent[engine] = {"status": _classify(flags), "paired_cells": len(rows), "reasons": sorted(flags),
                               "by_concurrency": loads,
                               "faster_on_all_metrics": not flags and all(
                                   load["faster_on_all_metrics"] for load in loads.values())}
    return {"status": _classify(reasons), "engines": list(engines), "reasons": sorted(reasons),
            "faster_on_all_metrics": not reasons and all(v["faster_on_all_metrics"] for v in by_opponent.values()),
            "by_opponent": by_opponent, "comparisons": checks}


def run(args, report, save, deadline):
    from ironmule.factual_gate import MAX_TOKENS, correct

    from .code_identity import sources_digest
    from .compare_servers import (
        StartupError,
        open_server,
        prepare_artifacts,
        refresh_identity,
    )
    from .compare_tokenizer import preflight

    prepare_artifacts(args)
    report["protocol"]["runner_sha256"] = sources_digest()
    report["artifacts"] = {"gguf_sha256": args.gguf_sha256, "tokenizer_sha256": args.tokenizer_sha256}
    ref_device = None
    for rep in range(args.repeats):
        data = workloads(args, rep)
        texts = [WARMUP]
        for performance, quality in data.values():
            texts.extend(performance)
            texts.extend(q.prompt for q in quality)
        offset = rep % len(args.engines)
        for engine in args.engines[offset:] + args.engines[:offset]:
            report["current"] = {"engine": engine, "repeat": rep, "concurrency": None}
            save("starting")
            remaining(deadline)
            try:
                with open_server(engine, args, rep, deadline) as server:
                    save("preflight")
                    if not server.get("version") or server.get("gguf_sha256") != args.gguf_sha256 or (
                            server.get("tokenizer_sha256") != args.tokenizer_sha256):
                        raise Unverified("server artifact or version identity unavailable")
                    device = server.get("device")
                    if not isinstance(device, str) or not device or (ref_device and device != ref_device):
                        raise Unverified("hardware identity unavailable or changed between arms")
                    ref_device = report["device"] = device
                    arm = {"engine": engine, "repeat": rep, "identity": server,
                           "tokenization": {"verified": False, "digest": None}}
                    report["arms"].append(arm)
                    save("preflight")
                    probe = preflight(engine, server, args, [conversation(WARMUP)], deadline)
                    if probe.get("verified") is not True or len(probe.get("prompt_tokens", [])) != 1:
                        raise Unverified(f"{engine} warmup tokenization failed: {probe.get('reason')}")
                    save("warmup")
                    warm = stream(engine, server, WARMUP, min(8, args.max_tokens), deadline)
                    check_usage([WARMUP], [warm], {WARMUP: probe["prompt_tokens"][0]})
                    served_lengths = [warm["prompt_tokens"]]
                    refresh_identity(engine, server, deadline)
                    if engine == "ironmule" and server.get("autonomous") is not True:
                        raise Unverified("autonomous IronMule serving was not verified after warmup")
                    if engine == "ironmule":
                        check_restarts(report["arms"])
                    for width, (prompts, cases) in data.items():
                        report["current"]["concurrency"] = width
                        save("benchmark")
                        rows, wall = batch(engine, server, prompts, width, args.max_tokens, deadline)
                        served_lengths.extend(r["prompt_tokens"] for r in rows)
                        result = {"engine": engine, "repeat": rep, "concurrency": width,
                                  **performance_metrics(rows, wall, visible_only=True), "quality": None}
                        report["runs"].append(result)
                        save("quality")
                        rows, _ = batch(engine, server, [q.prompt for q in cases], width, MAX_TOKENS, deadline)
                        served_lengths.extend(r["prompt_tokens"] for r in rows)
                        answers = {q.key: correct(q, row["text"]) for q, row in zip(cases, rows)}
                        result["quality"] = {"passed": sum(answers.values()), "total": len(answers), "answers": answers,
                                             "prompt_tokens": [r["prompt_tokens"] for r in rows]}
                        save("quality")
                    # Tokenize the timed inputs only now, so a server's tokenizer or template
                    # cache cannot be primed by our verifier before its first timed request.
                    save("preflight")
                    proof = preflight(engine, server, args, [conversation(t) for t in texts], deadline)
                    if proof.get("verified") is not True or len(proof.get("digest") or "") != 64:
                        raise Unverified(f"{engine} prompt verification failed: {proof.get('reason')}")
                    if proof.get("prompt_tokens") != served_lengths:
                        raise Unverified(f"{engine} served prompt lengths differ from its verified token IDs")
                    arm["tokenization"] = {"verified": True, "digest": proof["digest"]}
                    save("preflight")
            except Exception as exc:
                code = ("identity_unverified" if isinstance(exc, Unverified) or report["stage"] == "preflight"
                        else "launch_failed" if report["stage"] == "starting" else "measurement_failed")
                details = exc.report_fields() if isinstance(exc, StartupError) else {}
                error = f"{engine} server startup failed" if details else str(exc)[:600]
                report["failures"].append({**report["current"], "stage": report["stage"], "code": code,
                                           "error": error, **details})
                save(report["stage"])
                if time.monotonic() >= deadline:
                    raise TimeoutError("comparison budget exhausted") from exc
                if getattr(args, "stop_on_failure", False):
                    # No more pairs are possible under a complete-study contract. Preserve
                    # the original partial evidence, without disclosing a private startup log.
                    if details:
                        raise RuntimeError(error) from exc
                    raise
    save("evaluating")
    report["verdict"] = evaluate(report)


def arguments(argv):
    p = argparse.ArgumentParser(prog="ironmule compare", description=__doc__)
    p.add_argument("--engines", default=",".join(ENGINES), help="ironmule plus llama_cpp and/or vllm")
    p.add_argument("--gguf", required=True, type=Path, help="a single local GGUF weight file used by all three engines")
    p.add_argument("--tokenizer", required=True, type=Path, help="matching offline Hugging Face tokenizer/config folder")
    p.add_argument("--llama-server", type=Path, help="stock llama-server executable")
    p.add_argument("--stock-manifest", type=Path, help="attested clean-upstream executable and library SHA manifest")
    p.add_argument("--vllm", type=Path, help="vLLM executable")
    p.add_argument("--vllm-enforce-eager", action="store_true",
                   help="measure a vLLM eager fallback separately from its default configuration")
    p.add_argument("--ironmule", type=Path, help="IronMule executable; defaults to this interpreter's CLI")
    p.add_argument("--output", type=Path, help="live JSON report; defaults to benchmark-progress.json in product state")
    p.add_argument("--state-dir", type=Path, help="IronMule product state root")
    p.add_argument("--agent-dir", type=Path, help="dedicated persistent IronMule benchmark agent state")
    p.add_argument("--log-dir", type=Path, help="server log directory")
    p.add_argument("--gpu-memory-utilization", type=float, default=.88)
    p.add_argument("--seed", type=int, help="reproduce a workload; a new seed is generated by default")
    p.add_argument("--concurrency", default="1,8,32", help="comma-separated positive client counts")
    p.add_argument("--repeats", type=int, default=3, help="rotate engine order on each repeat")
    p.add_argument("--requests", type=int, default=8, help="minimum performance requests per load, at least concurrency")
    p.add_argument("--stress", action="store_true",
                   help="alternate short and shared-document requests and grade 36 tasks per load")
    p.add_argument("--max-tokens", type=int, default=32, help="maximum completion tokens in the timed traffic")
    p.add_argument("--budget-seconds", type=int, default=2700, help="whole comparison wall-time budget")
    p.add_argument("--stop-on-failure", action="store_true",
                   help="stop on the first technical failure and retain the incomplete report")
    p.add_argument("--context", type=int, default=2048, help="context tokens per sequence")
    p.add_argument("--startup-timeout", type=int, default=300, help="maximum time per server start, within total budget")
    args = p.parse_args(argv)
    selected = args.engines.split(",")
    if (len(selected) < 2 or selected[0] != "ironmule" or set(selected) - set(ENGINES)
            or len(selected) != len(set(selected))):
        p.error("--engines needs ironmule followed by one or both distinct competitors")
    args.engines = tuple(selected)
    if "llama_cpp" in selected and not args.llama_server or "vllm" in selected and not args.vllm:
        p.error("supply the executable for each selected competitor")
    try:
        args.concurrency = [int(value) for value in args.concurrency.split(",")]
    except ValueError:
        p.error("--concurrency expects comma-separated integers")
    if not 1 <= len(args.concurrency) <= 8 or len(set(args.concurrency)) != len(args.concurrency) or (
            not all(1 <= value <= 64 for value in args.concurrency)):
        p.error("choose between one and eight distinct concurrency levels in 1..64")
    if not (1 <= args.repeats <= 9 and 1 <= args.requests <= 128 and 1 <= args.max_tokens <= 2048
            and args.budget_seconds > 0 and args.startup_timeout > 0 and args.context > args.max_tokens
            and 0 < args.gpu_memory_utilization <= 1):
        p.error("invalid benchmark bounds (see --help)")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        p.error("--seed must be an unsigned 32-bit integer")
    args.seed = secrets.randbits(32) if args.seed is None else args.seed
    args.state_dir = ProductStore(args.state_dir).root
    args.output = (args.output or Path(os.environ.get("IRONMULE_BENCH_PROGRESS") or
                                     args.state_dir / "benchmark-progress.json")).expanduser().absolute()
    return args


def _print_loads(verdict):
    for engine, opponent in verdict["by_opponent"].items():
        for width, load in opponent["by_concurrency"].items():
            prefix = f"{engine} clients={width} pairs={load['paired_cells']} {load['status']}"
            if load["status"] == "incomplete":
                print(prefix, ", ".join(load["reasons"]))
                continue
            metrics = load["ratios"]
            values = " ".join(f"{label}={metrics[key]['median']:.3f}x" for key, label in (
                ("throughput_ratio", "tok/s"), ("request_rate_ratio", "req/s"),
                ("ttft_median_ratio", "TTFT-median"), ("ttft_p95_ratio", "TTFT-p95"),
                ("tpot_median_ratio", "TPOT-median"), ("tpot_p95_ratio", "TPOT-p95"),
                ("first_gap_p95_ratio", "first-gap-p95"), ("max_gap_p95_ratio", "max-gap-p95")) if key in metrics)
            print(prefix, values, f"lost_answers={load['lost_answers']}/{load['correct_reference_answers']}",
                  f"faster_on_all_metrics={load['faster_on_all_metrics']}", ", ".join(load["strict_reasons"]))


def _write_report(path, report):
    # Up to 27,648 timed responses with per-request latency samples. Use the
    # monitor's 4 MiB limit for reports only, including archived watch cycles.
    _atomic_write(path, report, compact_limit=4 << 20)


def main(argv=None):
    args = arguments(argv)
    started = time.monotonic()
    deadline = started + args.budget_seconds
    args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    protocol = compare_stress.PROTOCOL if args.stress else PROTOCOL
    report = {"schema": "ironmule.compare.v1", "protocol": {"id": protocol, "seed": args.seed,
              "ttft_definition": TTFT_DEFINITION, "tpot_definition": TPOT_DEFINITION,
              "gap_definition": GAP_DEFINITION,
              "engines": list(args.engines), "repeats": args.repeats, "concurrency": args.concurrency, "requests": args.requests,
              "max_tokens": args.max_tokens, "context": args.context, "budget_seconds": args.budget_seconds,
              "vllm_mode": "enforce_eager" if args.vllm_enforce_eager else "default"},
              "run_id": uuid.uuid4().hex, "status": "running", "stage": "initializing", "started_at": utc_now(),
              "model": args.gguf.name, "device": "unverified", "host_arch": platform.machine(),
              "current": {}, "arms": [], "runs": [], "failures": [], "verdict": {"status": "pending", "reasons": []}}

    def save(stage):
        report.update(stage=stage, updated_at=utc_now(), elapsed_seconds=round(time.monotonic() - started, 3))
        _write_report(args.output, report)

    with args.output.with_name("." + args.output.name + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Another comparison is writing {args.output}", file=sys.stderr)
            return 1
        save("initializing")
        try:
            run(args, report, save, deadline)
        except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - persist the actual partial result and stage
            code = "identity_unverified" if isinstance(exc, Unverified) else {
                "starting": "launch_failed", "initializing": "invalid_input", "preflight": "identity_unverified"}.get(report["stage"], "measurement_failed")
            timed_out = isinstance(exc, TimeoutError) or time.monotonic() >= started + args.budget_seconds
            if isinstance(exc, KeyboardInterrupt):
                code = "interrupted"
            elif timed_out:
                code = "budget_exhausted"
            report.update(status="timeout" if timed_out else "error", error_code=code, error=str(exc)[:600],
                          verdict={"status": "incomplete", "reasons": [code]})
            if report["stage"] != "evaluating":
                verdict = evaluate(report)
                verdict["reasons"].append(code)
                report["verdict"] = verdict
            save(report["stage"])
            print(f"{code}: {report['error']} (report {args.output})", file=sys.stderr)
            if isinstance(exc, KeyboardInterrupt):
                return 130
            return 124 if timed_out else 1
        report["status"] = "error" if report["failures"] else "complete"
        if report["failures"]:
            report["error_code"] = report["failures"][-1]["code"]
        save("finished")
    _print_loads(report["verdict"])
    print(f"{report['verdict']['status']}: {args.output}")
    return 1 if report["failures"] else 0
