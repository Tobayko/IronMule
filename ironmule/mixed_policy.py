"""Short-prompt screening on fixed and learned arrival splits, separate from the paired HTTP verdict."""

from __future__ import annotations

import math
from statistics import mean, median

from ._experience_store import DIGEST

SPLIT = "staggered-split-v3"
DEEP = "staggered-lead-v2"
LEAD = "staggered-lead-v1"
LEGACY = "short-prefill-v1"
VERSION = "short-prefill-v2"
# Expected pair, short triple and short quad counts over the original ten waves.
# Each 16-prompt mixed wave has equal-length runs of 2, 1, 3, 4, 1 and 5.
GROUPS = {2: (42, 0, 0), 3: (38, 4, 0), 4: (34, 4, 2)}
# This is a separate dispatch rule, never an extra cap in the legacy search.
# One 3x55 batch replaces a pair and a single in each sorted mixed repetition.
ODD_GROUPS = (40, 2, 0)


def _observed(panel):
    """Cross-check a separate learned split without changing the historical controls."""
    from .wave_policy import PREFIXES

    trial = panel.get("stagger")
    cohort = "deferrals" in panel
    odd = "odd_triples" in panel
    required = {"split", "first_ms", "elapsed", "digest", "short_calls", "pairs"}
    if cohort:
        required.add("deferred")
        counts = panel["deferrals"]
        if ("bin_moves" in panel or "short_calls" not in panel or type(counts) is not list
                or counts != [0, 0] or any(type(v) is not int for v in counts)):
            raise ValueError("unexpected cohort deferral on a fixed control")
    if "bin_moves" in panel:
        required.add("moves")
    if "join_steps" in panel:
        required.add("joined")
        counts = panel["join_steps"]
        if (cohort or "bin_moves" in panel or "short_calls" not in panel or type(counts) is not list
                or counts not in ([0, 0], [0, 1]) or any(type(v) is not int for v in counts)):
            raise ValueError("unexpected first decode join")
    if odd:
        required.add("odd_triples")
        counts = panel["odd_triples"]
        if (cohort or "bin_moves" in panel or "join_steps" in panel or "short_calls" not in panel
                or type(counts) is not list or counts != [0, 1] or any(type(v) is not int for v in counts)
                or any(not 39 * n <= x <= 40 * n for x, n in zip(panel["short_calls"], (11, 10), strict=True))):
            raise ValueError("unexpected odd triple dispatch on fixed splits")
    if (type(trial) is not dict or set(trial) != required or "split_digests" not in panel or "leads" in panel
            or type(trial["split"]) is not int or trial["split"] not in PREFIXES
            or type(trial["digest"]) is not str or not DIGEST.fullmatch(trial["digest"])
            or odd and (type(trial["odd_triples"]) is not int or trial["odd_triples"] != 1)
            or any(type(trial[key]) is not int or trial[key] not in (0, 1)
                   for key in ("deferred", "moves", "joined") if key in trial)):
        raise ValueError("invalid observed split")
    expected = 6 if trial.get("deferred") else (4 if trial["split"] == 5 else 5) - int(odd)
    calls = trial["short_calls"]
    # A 3x55 batch is outside J8. Subtract all three requests from its count.
    batches = 16 - expected - 3 * int(odd) if "short_calls" in panel else 0
    if (type(trial["pairs"]) is not int or trial["pairs"] != expected or type(calls) is not int
            or not 39 * batches <= calls <= 40 * batches):
        raise ValueError("unexpected observed split execution")
    firsts, end = trial["first_ms"], trial["elapsed"]
    if (type(end) not in (int, float) or not 0 < end < 120000
            or type(firsts) is not list or len(firsts) != 16
            or any(type(v) not in (int, float) or not 0 < v <= end for v in firsts)
            or firsts != sorted(firsts)):
        raise ValueError("invalid observed split timings")


def _diagnosis(panel):
    """Only an odd holdout may expose a failed shape. No output text or IDs."""
    failure = panel["diagnosis"]
    if "odd_triples" not in panel or (failure is None) != panel["greedy"]:
        raise ValueError("inconsistent odd holdout diagnosis")
    if failure is None:
        return
    if (type(failure) is not dict or set(failure) != {"reason", "length", "width"}
            or failure["reason"] not in ("unsupported_shape", "missing_input", "dispatch", "tokens", "stop")
            or type(failure["length"]) is not int or type(failure["width"]) is not int
            or (failure["length"], failure["width"]) not in ((33, 8), (43, 3), (55, 3), (64, 3))):
        raise ValueError("invalid odd holdout diagnosis")


def check(sample, cap=None, *, version=VERSION):
    """Check all arrival observations even for candidates that will not be selected."""
    if version not in (LEGACY, VERSION) or (
        cap is not None and not (type(cap) is str and cap == "odd") and (type(cap) is not int or cap not in GROUPS)
    ):
        raise ValueError("invalid mixed probe configuration")
    m = sample["mixed"]
    fields = {"greedy", "triples", "quads", "digest", "first_ms", "elapsed", "split"}
    if (
        type(m) is not dict
        or set(m) - {"leads", "split_digests", "short_calls", "bin_moves", "stagger", "deferrals",
                     "join_steps", "odd_triples", "diagnosis"} != fields
        or type(m["greedy"]) is not bool
        or type(m["digest"]) is not str
        or not DIGEST.fullmatch(m["digest"])
        or any(type(m[k]) is not int for k in ("triples", "quads"))
        or any(type(sample[k]) is not int for k in ("pairs", "triples"))
        or any(
            type(m[k]) is not list or len(m[k]) != 2
            for k in ("first_ms", "elapsed", "split")
        )
        or m["split"] != [2, 10]
        or any(type(i) is not int for i in m["split"])
    ):
        raise ValueError("invalid staggered probe")
    if "diagnosis" in m:
        _diagnosis(m)
    if "split_digests" in m and (
        type(m["split_digests"]) is not list
        or len(m["split_digests"]) != 2
        or version != VERSION
        or any(type(v) is not str or not DIGEST.fullmatch(v) for v in m["split_digests"])
    ):
        raise ValueError("invalid staggered split digests")
    if "short_calls" in m and (
        "split_digests" not in m
        or type(m["short_calls"]) is not list
        or len(m["short_calls"]) != 2
        or any(type(v) is not int or not 39 * 6 <= v <= 40 * 16 for v in m["short_calls"])
    ):
        raise ValueError("invalid staggered short MMQ evidence")
    groups = sample["pairs"], m["triples"], m["quads"]
    odd = "odd_triples" in m
    if cap is not None and (cap == "odd") != odd:
        raise ValueError("unbound odd triple dispatch")
    if "bin_moves" in m and (
        "short_calls" not in m or "leads" in m or groups != GROUPS[2]
        or type(m["bin_moves"]) is not list or len(m["bin_moves"]) != 2
        or any(type(v) is not int or v not in (0, 1) for v in m["bin_moves"])
    ):
        raise ValueError("invalid late sequence placement")
    if odd or "stagger" in m or "deferrals" in m or "join_steps" in m:
        if version != VERSION or groups != (ODD_GROUPS if odd else GROUPS[2]) or sample["triples"]:
            raise ValueError("incompatible observed split")
        _observed(m)
    if "leads" in m and (
        version != VERSION
        or groups != GROUPS[2]
        or type(m["leads"]) is not list
        or m["leads"] != [1, 1] and ("split_digests" not in m or m["leads"] not in ([0, 1], [1, 0]))
        or m["leads"] == [1, 0] and "short_calls" not in m
        or any(type(n) is not int for n in m["leads"])
    ):
        raise ValueError("missing lead dispatch in a staggered wave")
    if sample["triples"]:
        # A frozen non-layout parent may already use long triples. Its 149-token
        # waves contribute 16 triples and four pairs, its two mixed waves 12 pairs.
        execution = sample.get("execution")
        if (
            version != VERSION
            or cap not in (None, 2)
            or sample["triples"] != 16
            or groups != (16, 0, 0)
            or type(execution) is not dict
            or set(execution) != {"native", "header", "calls"}
            or execution["header"] is not None
            or execution["calls"] is not None
        ):
            raise ValueError("invalid mixed long-triple control")
    elif not odd and (groups not in GROUPS.values() or (cap is not None and groups != GROUPS[cap])):
        raise ValueError("wrong short prefill dispatch")
    for firsts, end in zip(m["first_ms"], m["elapsed"], strict=True):
        if (
            type(end) not in (int, float)
            or not 0 < end < 120000
            or type(firsts) is not list
            or len(firsts) != 16
            or any(type(v) not in (int, float) or not 0 < v <= end for v in firsts)
            or firsts != sorted(firsts)
        ):
            raise ValueError("invalid staggered timings")


def matches(sample, reference):
    if "mixed" not in reference:
        return "mixed" not in sample
    observed = sample.get("mixed", {}).get("stagger", {})
    original = reference["mixed"].get("stagger", {})
    return (
        all(observed.get(key) == original.get(key) for key in ("split", "digest"))
        and "mixed" in sample
        and sample["mixed"]["greedy"]
        and reference["mixed"]["greedy"]
        and sample["mixed"]["digest"] == reference["mixed"]["digest"]
        and sample["mixed"].get("split_digests") == reference["mixed"].get("split_digests")
    )


def _costs(sample):
    """Preserve each mixed wave boundary, including the measured arrival shape."""
    data = sample["mixed"]
    first = sample["first_ms"][-2:] + data["first_ms"]
    ends = sample["elapsed"][-2:] + data["elapsed"]
    if "stagger" in data:
        first.append(data["stagger"]["first_ms"])
        ends.append(data["stagger"]["elapsed"])
    # Each wave has 16 requests. Its p95 is the last arrival at the first token.
    latency = [(median(w), w[-1], end) for w, end in zip(first, ends, strict=True)]
    long_decode = sum(
        sample["elapsed"][i] + 108 * sample["decode"][i] for i in range(8)
    )
    return latency, long_decode


def rank(samples, controls):
    """Estimate mixed latency at fixed decode settings. A projection never grants a promotion."""
    probes = [_costs(s) for s in samples]
    refs = [_costs(s) for s in controls]

    # Score the slower repetition against the faster control for each metric.
    def ratio(i, k):
        return math.log(
            max(row[i][k] for row, _ in probes) / min(row[i][k] for row, _ in refs)
        )

    costs = [[ratio(i, k) for k in range(3)] for i in range(4)]
    typical = mean(0.5 * p + 0.25 * q + 0.25 * t for p, q, t in costs)
    worst = max(0.0, *(x for row in costs for x in row))
    if "stagger" in controls[0]["mixed"]:
        # Additional pressure on the observed distribution. Keep the four
        # original waves and the independent long-decode floor intact.
        p, q, t = (ratio(4, k) for k in range(3))
        typical += 0.5 * p + 0.25 * q + 0.25 * t
        worst = max(worst, p, q, t)
    speed = math.log(max(t for _, t in probes) / min(t for _, t in refs))
    return round(typical + 0.4 * worst + 2 * max(0.0, speed + math.log(1.02)), 9)


def protects_decode(samples, previous, controls):
    """Extra screening only. Keep the decode projection and clear 2% over the parent."""
    if any(len(group) != 2 for group in (samples, previous, controls)):
        return False
    slow = max(_costs(s)[1] for s in samples)
    return slow <= max(_costs(s)[1] for s in previous) and 1.02 * slow < min(
        _costs(s)[1] for s in controls
    )
