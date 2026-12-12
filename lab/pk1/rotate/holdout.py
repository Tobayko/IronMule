"""Grade 180 unique short questions on the qualified local server after the overload test."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter

from ironmule.factual_gate import MAX_TOKENS, cases, correct
from ironmule_product import compare
from lab.pk1.rotate.transition import health


def questions():
    """Exclude the launch, HTTP comparison, stress and transition questions by text."""
    prior = [0, 7309, 7333] + [20261119 + i * 1009 + w for i in range(3) for w in (1, 8, 32)]
    prior += [20261212 + i * 101 for i in range(6)]
    used = {c.prompt for seed in prior for c in cases(seed)}
    groups = {"extraction": [], "arithmetic": []}
    for seed in range(20270101, 20270201):
        for case in cases(seed):
            if case.category in groups and len(groups[case.category]) < 90 and case.prompt not in used:
                groups[case.category].append(case)
                used.add(case.prompt)
        if all(len(group) == 90 for group in groups.values()):
            break
    else:
        raise RuntimeError("could not generate enough distinct questions")
    rng = random.Random(20270101)
    for group in groups.values():
        rng.shuffle(group)
    return [c for pair in zip(*groups.values(), strict=True) for c in pair]


def run(server):
    queries = questions()
    url = server["base_url"]
    before = health(url)
    deadline = time.monotonic() + 180
    records = []
    for wave in range(10):
        group = queries[18 * wave:18 * (wave + 1)]
        answers, _ = compare.batch("ironmule", server, [c.prompt for c in group], 32, MAX_TOKENS, deadline)
        missed = [c.key for c, reply in zip(group, answers, strict=True) if not correct(c, reply["text"])]
        records.append({"cases": [c.key for c in group], "missed": missed,
                        "finish": dict(Counter(r["finish_reason"] for r in answers))})
    after = health(url)
    delta = {key: after[key] - before[key] for key in before}
    digest = hashlib.sha256(json.dumps([q.prompt for q in queries]).encode()).hexdigest()
    return {"prompt_sha256": digest, "limit": MAX_TOKENS, "concurrency_limit": 32, "waves": records, "delta": delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8866")
    parser.add_argument("--model", default="gguf/Qwen3-32B-Q4_K_M")
    args = parser.parse_args()
    report = run({"base_url": args.url, "model_id": args.model})
    print(json.dumps(report, allow_nan=False, indent=2))
    if report["delta"] != {"completed_requests": 180, "failed_requests": 0, "cancelled_requests": 0}:
        raise SystemExit("unexpected request totals on this isolated server")
    if any(row["missed"] for row in report["waves"]):
        raise SystemExit("one or more holdout questions failed")


if __name__ == "__main__":
    main()
