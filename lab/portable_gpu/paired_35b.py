"""Measure and grade the Qwen3.5-35B-A3B product loopback workload."""
from __future__ import annotations

import hashlib
import http.client
import json
import math
import random
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

from ironmule.factual_gate import MAX_TOKENS, FactCase, cases, correct

WIDTHS = (2, 4, 8, 16)
SCHEDULE = (*WIDTHS, 8, 4, 2)
SEEDS = (44021, 44117)
HIGHER = ("output_tps", "per_user_tps", "requests_per_s")
LOWER = ("ttft_p50_ms", "ttft_p95_ms", "latency_p50_ms", "latency_p95_ms")
COPY_LIMIT = 128
SCHEMA = "ironmule.paired-35b.v1"


@dataclass(frozen=True)
class Task:
    key: str
    prompt: str
    expected: str
    limit: int
    question: FactCase | None = None

    def grade(self, answer):
        if self.question is not None:
            return correct(self.question, answer)
        return (bool(re.fullmatch(r"\s*\d+(?:[\s,]+\d+)*\s*", answer))
                and [int(x) for x in re.findall(r"\d+", answer)] == list(map(int, self.expected.split())))


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _workload(seed):
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("invalid workload seed")
    copy = []
    for phase, width in enumerate(SCHEDULE):
        for repeat in range(2):
            wave = []
            for index in range(width):
                rng = random.Random(f"{seed}:{phase * 2 + repeat}:{index}")
                answer = " ".join(str(rng.randrange(10, 100)) for _ in range(40))
                prompt = "Copy these numbers exactly in the same order. Output only the numbers separated by spaces: " + answer
                wave.append(Task(f"{phase}:{repeat}:{index}", prompt, answer, COPY_LIMIT))
            copy.append(wave)
    questions = [Task(case.key, case.prompt, case.expected, MAX_TOKENS, case)
                 for case in cases(seed + 100000)]
    return copy, [questions[i:i+max(WIDTHS)] for i in range(0, len(questions), max(WIDTHS))]


def workload_digest(seed):
    copy, quality = _workload(seed)
    return _digest([SCHEMA, seed, [[asdict(task) for task in wave] for wave in copy],
                    [[asdict(task) for task in wave] for wave in quality]])


def _timeout(timeout, deadline):
    remaining = deadline - time.monotonic() if deadline is not None else timeout
    if remaining <= 0:
        raise TimeoutError("benchmark deadline elapsed")
    return min(timeout, remaining)


def _request(address, model, task, barrier, started, timeout, deadline):
    payload = {"model": model, "messages": [{"role": "user", "content": task.prompt}],
               "max_tokens": task.limit, "temperature": 0, "top_p": 1, "stream": True}
    barrier.wait()
    start = started[0]
    conn = http.client.HTTPConnection(*address, timeout=_timeout(timeout, deadline))
    first, usage, reason, pieces = None, None, None, []
    done = False
    response = None
    characters = 0
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
            raise ValueError(f"unexpected chat response status or type ({response.status})")
        while True:
            _timeout(timeout, deadline)
            line = response.readline(65537)
            if not line:
                break
            if len(line) > 65536:
                raise ValueError("oversized SSE frame")
            if not line.strip() or line.startswith(b":"):
                continue
            if not line.startswith(b"data:"):
                raise ValueError("unexpected SSE field")
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            chunk = json.loads(data)
            if "error" in chunk or not isinstance(chunk.get("choices"), list) or len(chunk["choices"]) > 1:
                raise ValueError("invalid chat chunk")
            for choice in chunk["choices"]:
                if choice.get("index") != 0 or reason is not None:
                    raise ValueError("unexpected chat choice")
                delta = choice.get("delta", {})
                content = delta.get("content")
                if delta.get("reasoning_content") or (content is not None and not isinstance(content, str)):
                    raise ValueError("expected text-only chat")
                if content:
                    characters += len(content)
                    if characters > 65536:
                        raise ValueError("oversized completion")
                    first = first or time.monotonic()
                    pieces.append(content)
                reason = choice.get("finish_reason")
            if chunk.get("usage") is not None:
                if usage is not None:
                    raise ValueError("duplicate usage record")
                usage = chunk["usage"]
        end = time.monotonic()
        _timeout(timeout, deadline)
    finally:
        if response is not None:
            response.close()
        conn.close()
    if not done or first is None or reason not in ("stop", "length") or not isinstance(usage, dict):
        raise ValueError("incomplete chat stream")
    prompt_tokens, tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if (type(prompt_tokens) is not int or prompt_tokens < 1 or type(tokens) is not int
            or not 1 <= tokens <= task.limit or usage.get("total_tokens") != prompt_tokens + tokens):
        raise ValueError("invalid chat usage")

    answer = "".join(pieces)
    return {"key": task.key, "prompt_sha256": _digest(task.prompt), "answer": answer, "answer_sha256": _digest(answer),
            "correct": reason == "stop" and task.grade(answer), "finish_reason": reason,
            "prompt_tokens": prompt_tokens, "completion_tokens": tokens, "total_tokens": usage["total_tokens"],
            "ttft_ms": (first - start) * 1000, "latency_ms": (end - start) * 1000}


def _wave(pool, address, model, tasks, timeout, deadline):
    started = []
    barrier = threading.Barrier(len(tasks) + 1, action=lambda: started.append(time.monotonic()),
                                timeout=_timeout(timeout, deadline))
    futures = [pool.submit(_request, address, model, task, barrier, started, timeout, deadline)
               for task in tasks]
    barrier.wait()
    rows = [future.result() for future in futures]
    return {"width": len(tasks), "elapsed_s": max(row["latency_ms"] for row in rows) / 1000,
            "requests": rows}


def _metrics(waves):
    rows = [row for wave in waves for row in wave["requests"]]
    seconds = sum(wave["elapsed_s"] for wave in waves)

    def percentile(key, p):
        values = sorted(row[key] for row in rows)
        return values[math.ceil(p * len(values)) - 1]

    return {"output_tps": sum(row["completion_tokens"] for row in rows) / seconds,
            "per_user_tps": statistics.median(row["completion_tokens"] * 1000 / row["latency_ms"] for row in rows),
            "requests_per_s": len(rows) / seconds,
            "ttft_p50_ms": statistics.median(row["ttft_ms"] for row in rows),
            "ttft_p95_ms": percentile("ttft_ms", .95),
            "latency_p50_ms": statistics.median(row["latency_ms"] for row in rows),
            "latency_p95_ms": percentile("latency_ms", .95),
            "accuracy": sum(row["correct"] for row in rows) / len(rows)}


def run(url, seed, *, model=None, timeout=120, deadline=None, observe=None):
    """Run timed number-copy waves, then separate factual, arithmetic and extraction checks."""
    uri = urlsplit(url)
    if (uri.scheme != "http" or uri.hostname not in ("127.0.0.1", "::1", "localhost")
            or uri.username is not None or uri.password is not None or uri.port == 0
            or uri.path not in ("", "/") or uri.query or uri.fragment):
        raise ValueError("expected a loopback HTTP service URL")
    if not math.isfinite(timeout) or timeout <= 0 or (deadline is not None and not math.isfinite(deadline)):
        raise ValueError("invalid timeout")
    address = (uri.hostname, uri.port or 80)
    copy, quality = _workload(seed)
    if model is None:
        conn = http.client.HTTPConnection(*address, timeout=_timeout(timeout, deadline))
        try:
            conn.request("GET", "/v1/models")
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError("unable to discover served model")
            raw = response.read(65537)
            if len(raw) > 65536:
                raise ValueError("oversized model registry response")
            models = json.loads(raw)["data"]
            if len(models) != 1:
                raise ValueError("expected one served model")
            model = models[0]["id"]
        finally:
            conn.close()
    if not isinstance(model, str) or not model:
        raise ValueError("invalid model id")

    completed = 0
    with ThreadPoolExecutor(max_workers=max(WIDTHS)) as pool:
        def measure(tasks):
            nonlocal completed
            wave = _wave(pool, address, model, tasks, timeout, deadline)
            completed += len(tasks)
            if observe is not None:
                # All streams ended. Never put health queries inside measured latencies.
                wave["worker"] = observe(completed)
            return wave

        copy_waves = [measure(tasks) for tasks in copy]
        quality_waves = [measure(tasks) for tasks in quality]
    metrics = _summarize(copy_waves)
    return {"seed": seed, "workload_sha256": workload_digest(seed), "metrics": metrics,
            "copy_waves": copy_waves, "quality_waves": quality_waves, "quality": _scores(quality, quality_waves),
            "passed": all(row["correct"] for wave in copy_waves + quality_waves for row in wave["requests"])}


def _summarize(copy_waves):
    metrics = {str(width): _metrics([wave for wave in copy_waves if wave["width"] == width])
               for width in WIDTHS}
    metrics["aggregate"] = _metrics(copy_waves)
    return metrics


def _scores(quality, quality_waves):
    scores = {}
    for tasks, wave in zip(quality, quality_waves, strict=True):
        for task, row in zip(tasks, wave["requests"], strict=True):
            score = scores.setdefault(task.question.category, {"correct": 0, "total": 0})
            score["correct"] += int(row["correct"])
            score["total"] += 1
    return scores


def _verify_waves(tasks, waves):
    for group, wave in zip(tasks, waves, strict=True):
        if type(wave["width"]) is not int or wave["width"] != len(group):
            raise ValueError("incorrect wave width")
        for task, row in zip(group, wave["requests"], strict=True):
            if row["key"] != task.key or row["prompt_sha256"] != _digest(task.prompt):
                raise ValueError("changed request workload")
            answer = row["answer"]
            if (not isinstance(answer, str) or not answer or _digest(answer) != row["answer_sha256"]
                    or row["finish_reason"] != "stop" or row["correct"] is not True or not task.grade(answer)):
                raise ValueError("failed answer verification")
            if (type(row["prompt_tokens"]) is not int or row["prompt_tokens"] < 1
                    or type(row["completion_tokens"]) is not int or not 1 <= row["completion_tokens"] <= task.limit
                    or type(row["total_tokens"]) is not int
                    or row["total_tokens"] != row["prompt_tokens"] + row["completion_tokens"]):
                raise ValueError("invalid request usage")
            first, latency = row["ttft_ms"], row["latency_ms"]
            if (type(first) not in (int, float) or type(latency) not in (int, float)
                    or not math.isfinite(latency) or not 0 < first <= latency):
                raise ValueError("invalid request timing")
        elapsed = max(row["latency_ms"] for row in wave["requests"]) / 1000
        if wave["elapsed_s"] != elapsed:
            raise ValueError("invalid wave timing")


def replay(data):
    """Regrade every answer and recompute each metric from the archived requests."""
    try:
        seed = data["seed"]
        copy, quality = _workload(seed)
        if data["passed"] is not True or data["workload_sha256"] != workload_digest(seed):
            raise ValueError("unqualified workload")
        copy_waves, quality_waves = data["copy_waves"], data["quality_waves"]
        _verify_waves(copy, copy_waves)
        _verify_waves(quality, quality_waves)
        metrics = _summarize(copy_waves)
        if _digest(metrics) != _digest(data["metrics"]) or _digest(_scores(quality, quality_waves)) != _digest(data["quality"]):
            raise ValueError("inconsistent benchmark summary")
        return metrics
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("invalid benchmark record") from exc
