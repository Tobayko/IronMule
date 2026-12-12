"""One-server overload and recovery. No comparator or controller training data."""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from urllib.request import urlopen

from ironmule.factual_gate import MAX_TOKENS, cases, correct
from ironmule_product import compare


def health(url):
    with urlopen(url.rstrip("/") + "/health", timeout=5) as response:
        state = json.load(response)
    if not (state.get("ready") and state.get("device") == "gpu" and state["ggml"]["gate"]["passes"]):
        raise RuntimeError("expected a ready, qualified GPU worker")
    return {key: state[key] for key in ("completed_requests", "failed_requests", "cancelled_requests")}


def transition(server, width, seed, deadline):
    prompts = compare.performance_prompts(seed, width, max(8, width))
    timed, wall = compare.batch("ironmule", server, prompts, width, 64, deadline)
    metrics = compare.performance_metrics(timed, wall, visible_only=True)
    if len(timed) != len(prompts) or any(row["finish_reason"] == "length" and row["tokens"] != 64 for row in timed):
        raise RuntimeError("missing or truncated response")
    tests = cases(seed)
    answers, _ = compare.batch("ironmule", server, [t.prompt for t in tests], width, MAX_TOKENS, deadline)
    missed = [t.key for t, row in zip(tests, answers, strict=True) if not correct(t, row["text"])]
    return {"width": width, "seed": seed, "limit": 64, "checks": len(tests), "missed": missed,
            "finish": dict(Counter(r["finish_reason"] for r in timed)),
            **{name: metrics[name] for name in ("requests", "completion_tokens", "wall_s", "tokens_per_second",
                                               "ttft_p95_ms", "first_gap_p95_ms", "max_gap_p95_ms")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8866")
    parser.add_argument("--model", default="gguf/Qwen3-32B-Q4_K_M")
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()
    server = {"base_url": args.url, "model_id": args.model}
    before = health(args.url)
    deadline = time.monotonic() + 240
    rows = [transition(server, width, args.seed + i * 101, deadline)
            for i, width in enumerate((1, 8, 32, 64, 8, 1))]
    after = health(args.url)
    delta = {key: after[key] - before[key] for key in before}
    expected = sum(r["requests"] + r["checks"] for r in rows)
    print(json.dumps({"delta": delta, "waves": rows}, allow_nan=False))
    if delta != {"completed_requests": expected, "failed_requests": 0, "cancelled_requests": 0}:
        raise SystemExit("unexpected request totals on this isolated server")
    if any(row["missed"] for row in rows):
        raise SystemExit("one or more holdout questions failed")


if __name__ == "__main__":
    main()
