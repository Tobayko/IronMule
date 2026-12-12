"""Measure GGUF chat rendering and tokenization offline, without loading model weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from ironmule.gguf_tokenizer import GgufTokenizer
from ironmule.pilot import usable_cores
from ironmule_product import compare, worker

# The upstream vocabulary-only Qwen2 fixture may lack the model's chat template.
CHATML = ("{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
          "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def measure(tokenizer, width, pairs):
    seed = 20261119 + width
    prompts = compare.performance_prompts(seed, width, width)
    requests = [{"messages": compare.conversation(prompt)} for prompt in prompts]

    def serial():
        return [worker._render(tokenizer, request["messages"]) for request in requests]

    def adaptive():
        result = worker._render_many(tokenizer, requests)
        return serial() if result is None else result

    reference = serial()  # Compile the chat template, leaving the adaptive probe in the first timed pair.
    samples = {"serial": [], "adaptive": []}
    for index in range(pairs):
        for render in ((serial, adaptive) if index % 2 else (adaptive, serial)):
            start = perf_counter_ns()
            tokens = render()
            samples[render.__name__].append((perf_counter_ns() - start) / 1e6)
            if tokens != reference:
                raise ValueError(f"{render.__name__} changed token IDs at width {width}, pair {index + 1}")
    return {"width": width, "seed": seed, "pairs": pairs, "equal_ids": True, "prompt_tokens": sum(map(len, reference)),
            "median_ms": {name: median(times) for name, times in samples.items()}, "samples_ms": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True, help="Local GGUF or llama.cpp Qwen2 vocabulary fixture")
    parser.add_argument("--pairs", type=int, default=15)
    parser.add_argument("--chatml", action="store_true", help="Allow a ChatML template for vocabulary-only fixtures")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    tokenizer = GgufTokenizer(str(args.gguf))
    try:
        fallback = not tokenizer.chat_template
        if fallback:
            if not args.chatml:
                parser.error("No embedded template. For the Qwen2 vocabulary fixture, add --chatml.")
            tokenizer.chat_template = CHATML
        print(json.dumps({"gguf": args.gguf.name, "usable_cores": usable_cores(), "fixture_template": fallback,
                          "results": [measure(tokenizer, n, args.pairs) for n in (8, 32)]}, allow_nan=False))
    finally:
        tokenizer.close()


if __name__ == "__main__":
    main()
