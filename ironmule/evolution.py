"""Learn combinations of bounded MoE and scheduler edits from held-out GGML traces."""
from __future__ import annotations

import itertools
import math
import re
from statistics import mean

from ._experience_store import encode, sha
from .moe_codegen import ROWS, STRIPES, TILES, TIMING_FIELDS

AXES = {"tile": TILES, "stripe": STRIPES, "rows": ROWS, "graph": (0, 1), "packed": (0, 1), "ordered": (0, 1)}
BASE = {"tile": 0, "stripe": 0, "rows": 2, "graph": 0, "packed": 0, "ordered": 0}
COMBINATIONS = 6


def validate(plan):
    if type(plan) is dict and "layout" in plan:
        from .moe_codegen import _plan

        _plan(plan)
        return
    fields = {**AXES, **TIMING_FIELDS} if type(plan) is dict and "triple" in plan else AXES
    if (type(plan) is not dict or plan.keys() != fields.keys()
            or any(type(plan[k]) is not int or plan[k] not in choices for k, choices in fields.items())):
        raise ValueError("invalid bounded strategy")


def _key(plan):
    validate(plan)
    if "triple" in plan:
        raise ValueError("strategy requires timing evidence")
    return tuple(plan[k] for k in AXES)


def tried(trials):
    """Do not nominate a withdrawn, failed or previously tried specialization."""
    return [t["strategy"] for t in trials if "strategy" in t]


def start(champion, trials):
    if not champion:
        raise ValueError("strategy search needs a qualified parent")
    baseline = champion.get("strategy", BASE)
    validate(baseline)
    return {"champion": sha(encode(champion)), "baseline": dict(baseline),
            "tried": tried(trials), "rows": []}


def check_sample(sample, reference=None):
    if (type(sample) is dict and "p95" in sample) or reference and "p95" in reference:
        from . import ttft_policy
        return ttft_policy.check_sample(sample, reference)
    if (type(sample) is not dict or set(sample) != {"digest", "prefill", "decode", "pairs", "compact", "fallback"}
            or type(sample["digest"]) is not str or not re.fullmatch("[0-9a-f]{64}", sample["digest"])
            or any(type(sample[k]) is not int for k in ("pairs", "compact", "fallback"))
            or sample["pairs"] != 36 or sample["fallback"] or sample["compact"] < 76
            or any(type(sample[k]) is not list or len(sample[k]) != 10
                   or any(type(v) not in (int, float) or not 0 < v < 120000 for v in sample[k])
                   for k in ("prefill", "decode"))):
        raise ValueError("invalid held-out measurement")
    if reference and (sample["digest"], sample["compact"]) != (reference["digest"], reference["compact"]):
        raise ValueError("held-out token stream or dispatch changed")


def _cost(sample, ref):
    # Compare matched widths. Project a long decode and penalize slow first
    # tokens, including the worst regression across the two repeats per width.
    times, first = [], []
    for pos in range(0, 10, 2):
        def avg(data, field, i=pos):
            return mean(data[field][i:i + 2])

        p, q = avg(sample, "prefill"), avg(ref, "prefill")
        first.append(math.log(p / q))
        times.append(math.log((p + 120 * avg(sample, "decode")) / (q + 120 * avg(ref, "decode"))))
    return round(.75 * mean(times) + .25 * mean(first) + .2 * max(0., *first, *times), 9)


def _observed(screen):
    ref = screen["rows"][0]["sample"]
    check_sample(ref)
    for row in screen["rows"]:
        sample = row.get("sample")
        if sample is not None:
            check_sample(sample)
            if sample["digest"] == ref["digest"] and sample["compact"] == ref["compact"]:
                yield _key(row["plan"]), _cost(sample, ref)


def next_plan(screen):
    """Measure single edits first, then refit additive effects and explore interactions."""
    if "protocol" in screen:
        from . import ttft_policy
        return ttft_policy.next_plan(screen)
    base, rows = screen["baseline"], screen["rows"]
    initial = [base] + [dict(base, **{k: v}) for k, vs in AXES.items() for v in vs if v != base[k]]
    if len(rows) < len(initial):
        return initial[len(rows)]
    if len(rows) >= len(initial) + COMBINATIONS:
        return None

    origin = _key(base)
    seen = {_key(row["plan"]) for row in rows}
    forbidden = {_key(p) for p in screen["tried"]} | seen | {_key(BASE)}
    samples = list(_observed(screen))
    # Each one-hot feature is a change from the incumbent. Regularized
    # coordinate descent keeps sparse interactions from dominating.
    def edits(key):
        return tuple((i, v) for i, v in enumerate(key) if v != origin[i])

    data = [(edits(k), cost) for k, cost in samples]
    weights = {e[0]: 0. for e, _ in data if len(e) == 1}
    counts = {f: sum(f in e for e, _ in data) for f in weights}
    for _ in range(8):
        for f in weights:
            residuals = [y - sum(weights[g] for g in e if g != f) for e, y in data if f in e]
            weights[f] = sum(residuals) / (.5 + counts[f])
    candidates = []
    for key in itertools.product(*AXES.values()):
        features = edits(key)
        if key in forbidden or not 2 <= len(features) <= 4 or any(f not in weights for f in features):
            continue
        estimate = sum(weights[f] for f in features)
        novelty = mean(1 / counts[f] for f in features)
        candidates.append((round(estimate - .006 * novelty, 8), key))
    if candidates:
        return dict(zip(AXES, min(candidates)[1], strict=True))
    return None


def winner(screen):
    if "protocol" in screen:
        from . import ttft_policy
        return ttft_policy.winner(screen)
    excluded = {_key(p) for p in [BASE, screen["baseline"], *screen["tried"]]}
    scores = [(score, key) for key, score in _observed(screen) if key not in excluded]
    if scores:
        return dict(zip(AXES, min(scores)[1], strict=True))
    return None


def validate_screen(screen, plan, champion, *, history=None):
    """Reconstruct every choice from its preceding samples, including the nomination."""
    validate(plan)
    if "triple" in plan:
        from . import ttft_policy
        return ttft_policy.validate_screen(screen, plan, champion, history=history)
    replay = start(champion, [])
    if (type(screen) is not dict or screen.keys() != replay.keys() or type(screen["rows"]) is not list
            or not screen["rows"] or type(screen["tried"]) is not list
            or screen["champion"] != replay["champion"] or _key(screen["baseline"]) != _key(replay["baseline"])
            or len({_key(p) for p in screen["tried"]}) != len(screen["tried"])):
        raise ValueError("unbound strategy evidence")
    replay["tried"] = screen["tried"]
    for row in screen["rows"]:
        if (type(row) is not dict or set(row) not in ({"plan", "sample"}, {"plan", "error"})
                or row["plan"] != next_plan(replay)):
            raise ValueError("strategy search diverged")
        validate(row["plan"])
        if "sample" in row:
            check_sample(row["sample"])
        elif not replay["rows"] or type(row["error"]) is not str or not row["error"]:
            raise ValueError("missing held-out control or invalid probe failure")
        replay["rows"].append(row)
    if next_plan(replay) is not None or winner(replay) != plan:
        raise ValueError("incomplete search or unselected strategy")
