"""Generate and rank *experiments* for a recurring queue. No inference-time model calls.

A small linear bandit learns differences between measured schedules. The estimator
is rebuilt from the local workload ledger, so a restart never loses a negative
trial and no mutable optimizer state has to agree with the serving rules.
"""
from __future__ import annotations

from bisect import bisect_right
from itertools import accumulate
import math
import statistics

MAX_TRIALS = 12  # per workload and hardware binding, across incumbent changes


def ceiling(binding):
    # With packed prefill a prompt wave can exceed the context of any one sequence.
    return binding["batch_cap"] if binding.get("pack") else binding["seq_ctx"]


def _features(lengths, budget, binding):
    """First-wave coverage and potential native micro-batch utilization, before KV reuse."""
    capacity = sum(lengths) if binding.get("shared") else ceiling(binding)
    physical = binding.get("ubatch", 512)
    slots = min(len(lengths), binding.get("cap", len(lengths)))
    used = width = 0
    for length in lengths[:slots]:
        if width and used + length > (budget or capacity):
            break
        used += length
        width += 1
    fraction = used / sum(lengths)
    share = width / len(lengths)
    fill = used / (math.ceil(used / physical) * physical)
    return (share, fraction, 4 * share * (1 - share), 4 * fraction * (1 - fraction),
            fill, min(1., used / physical), float(used <= physical))


def _reward(trial):
    # An answer mismatch gives no speed credit. Unchanged execution has no measured gain.
    if "quality" in trial["reasons"]:
        return -1.
    if "unchanged_execution" in trial["reasons"]:
        return 0.
    gains = []
    for pair in trial["holdout"]:
        a, b = pair["incumbent"], pair["candidate"]
        speed = math.log(b["tokens_per_second"]) - math.log(a["tokens_per_second"])
        delay = max(0., *(math.log(b[k]) - math.log(a[k]) for k in ("median_ttft_ms", "p95_ttft_ms")))
        gains.append(max(-1., min(1., speed - delay)))
    return statistics.median(gains)


def candidate_budgets(lengths, incumbent, binding, history=()):
    """Whole-prompt cuts feasible for this workload, also used to verify saved actions."""
    prefix = list(accumulate(lengths))
    slots = min(len(lengths), binding.get("cap", len(lengths)))
    # A cold split-KV call cannot admit more prompts than fit the logical batch or the slots.
    # Prices change within a 16-token workload bin. Do not retry an identical split just
    # because the same number of prompts now ends a few tokens earlier or later.
    capacity = ceiling(binding)

    def boundary(sizes, budget):
        if not budget and binding.get("shared"):
            return slots
        used = list(accumulate(sizes)) if sizes is not lengths else prefix
        return min(slots, max(1, bisect_right(used, budget or capacity)))

    width = boundary(lengths, incumbent)
    tested = {boundary(r["selection"]["prompt_lengths"], r["candidate_budget"]) for r in history
              if r["incumbent_budget"] == incumbent
              and boundary(r["selection"]["prompt_lengths"], incumbent) == width}
    largest = boundary(lengths, 0)
    cuts = [v for v in prefix[:largest - 1] if v < capacity]
    # Retain the two inexpensive probes on small CPU queues. Larger bursts and
    # accelerator queues can explore every distinct first-wave boundary.
    small = binding["provider"] == "cpu" and len(lengths) <= 4
    if small:
        cuts = [v for v in cuts if v in (lengths[0], prefix[len(lengths) // 2 - 1])]
    return [v for v in [*cuts, 0] if v != incumbent and boundary(lengths, v) != width
            and boundary(lengths, v) not in tested]


def propose(lengths, incumbent, binding, history):
    """Return one untested whole-prompt cut or the unmodified schedule (zero)."""
    if len(history) >= MAX_TRIALS:
        return None
    candidates = candidate_budgets(lengths, incumbent, binding, history)
    if not candidates:
        return None
    if not history or (binding["provider"] == "cpu" and len(lengths) <= 4):
        # A whole burst below one physical batch would otherwise leave a tiny last wave.
        first = candidates[0]
        if binding.get("pack") and not incumbent and not history:
            target = binding["ubatch"]
            total = sum(lengths[:binding.get("cap")])
            if total <= target:
                target = total / 2
            first = min(candidates, key=lambda v: abs(v - target))
        return {"budget": first, "method": "initial_cut", "observations": len(history)}

    import numpy as np

    def delta(sizes, candidate, base):
        return np.subtract(_features(sizes, candidate, binding), _features(sizes, base, binding))

    x = np.array([delta(r["selection"]["prompt_lengths"], r["candidate_budget"], r["incumbent_budget"])
                  for r in history])
    y = np.array([_reward(r) for r in history])
    design = x.T @ x + np.eye(x.shape[1])
    arms = np.array([delta(lengths, v, incumbent) for v in candidates])
    projected = np.linalg.solve(design, arms.T).T
    mean = projected @ (x.T @ y)
    uncertainty = np.sqrt(np.maximum(0., (projected * arms).sum(axis=1)))
    best = int(np.argmax(mean + .1 * uncertainty))
    return {"budget": candidates[best], "method": "linucb", "observations": len(history),
            "predicted_reward": float(mean[best]), "uncertainty": float(uncertainty[best])}
