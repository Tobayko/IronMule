"""One-server follow-up to the archived comparison. No vLLM reference exists for this load."""
from __future__ import annotations

import argparse
import json
import time

from ironmule.factual_gate import MAX_TOKENS, correct
from ironmule_product import compare, compare_stress


def run(server, width, seed, deadline):
    cases = compare._holdout(seed, True)
    timed, wall = compare.batch("ironmule", server, compare_stress.timed_prompts(seed, width, width),
                                width, 32, deadline)
    metrics = compare.performance_metrics(timed, wall, visible_only=True)
    rows, elapsed = compare.batch("ironmule", server, [r.prompt for r in cases], width, MAX_TOKENS, deadline)
    missed = [r.key for r, x in zip(cases, rows, strict=True) if not correct(r, x["text"])]
    return {"width": width, "protocol": compare_stress.PROTOCOL, "seed": seed, "score": len(cases) - len(missed),
            "missed": missed, "elapsed": elapsed, "metrics": metrics}


def cadence(server, width, seed, deadline):
    """Check first-to-second and worst visible pauses on a fresh mix of short and long requests."""
    prompts = compare.performance_prompts(seed, width, max(8, width))
    timed, wall = compare.batch("ironmule", server, prompts, width, 32, deadline)
    metrics = compare.performance_metrics(timed, wall, visible_only=True)
    if metrics["completion_tokens"] != 32 * len(prompts):
        raise ValueError("cadence comparison needs all responses to reach 32 tokens")
    return {"width": width, "protocol": "pk1-visible", "seed": seed, "metrics": metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="gguf/Qwen3-32B-Q4_K_M")
    parser.add_argument("--seed", type=int, default=7301)
    parser.add_argument("--cadence-seed", type=int, help="Append fresh PK1 streaming timings after the quality checks")
    args = parser.parse_args()
    server = {"base_url": args.url, "model_id": args.model}
    deadline = time.monotonic() + 210
    for width in (8, 32):
        print(json.dumps(run(server, width, args.seed + width, deadline), allow_nan=False), flush=True)
    if args.cadence_seed is not None:
        for width in (1, 8, 32):
            result = cadence(server, width, args.cadence_seed + width, deadline)
            print(json.dumps(result, allow_nan=False), flush=True)
