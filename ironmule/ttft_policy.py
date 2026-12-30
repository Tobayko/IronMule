"""Latency-first selection with matched-width probes and a separate throughput objective."""
from __future__ import annotations

import itertools
import math
import re
from statistics import mean, median

from . import (
    arrival_policy,
    burst_probe,
    evolution,
    layout_policy,
    mixed_policy,
    tail_policy,
    ttft_feedback,
    wave_policy,
)
from ._experience_store import encode, sha

MIXED = mixed_policy.VERSION
PROTOCOL = "ttft-v1"
POOLED = "ttft-pooled-v2"
CONTINUATION = "paired-continuation-v1"
WIDTH_SEARCH = "two-countermap-v1"
SHORT_WAVE = "short-first-v1"
SHORT_VERSION = "j8-j16-short-v1"
WAKE_VERSION = "j8-j16-wake-v1"
BEFORE_VERSION = "j8-j16-before-v1"
BEFORE = "fifo-before-v1"
PREFIX_VERSION = "j8-j16-prefix-v1"
LIVE_VERSION = "j8-j16-live-y-v1"
PREFIX = "paired-prefix-v1"
MIXED_DECODE = "mixed-rows-v1"
MIXED_DECODE_SHA = "6b3d7de78bdc1d664e9d22d0a84553f08d7f5846fccb299d2f31fa6ece91a30c"
FIFO_WAKE = "fifo-wake-v1"
WAKE_COST_SHA = "95a850e820bb8185d2c97cb103e084d0a1f8a1433aace2b0b0272ea115b5483a"
DEFAULT = dict(evolution.BASE, burst=0, triple=0, gather=0)
# Use the two striped decode layouts that improved both previous HTTP orders.
# Vary the queue delay only between full trials. Direct probes do not see HTTP arrivals.
OPTIONS = {"stripe": (8, 32), "tile": (0, 24), "burst": (0, 1), "triple": (0, 1),
           "packed": (0, 1), "ordered": (0, 1)}
TIMES = ("prefill", "p95", "elapsed", "decode")
EXTRA = 6


def start(champion, trials, *, protocol=PROTOCOL, routes=None, parent=None, screen_binary=None,
          active=None, history=None):
    if protocol not in (PROTOCOL, POOLED, layout_policy.PROTOCOL):
        raise ValueError("unknown latency objective")
    runtime = champion.get("runtime")
    width_search = isinstance(runtime, dict) and "width_search" in runtime
    if width_search and (protocol != layout_policy.PROTOCOL or runtime["width_search"] != WIDTH_SEARCH
                         or runtime.get("width8") != "exact-eight-v1"
                         or runtime.get("partial_dispatch") != arrival_policy.PARTIAL
                         or runtime.get("tail_dispatch") != wave_policy.TAIL
                         or runtime.get("early_dispatch") != wave_policy.EARLY
                         or runtime.get("mixed_lead") != mixed_policy.SPLIT
                         or any(k.startswith(("odd_", "packet_", "narrow_", "late_pair_", "join_"))
                                for k in runtime)):
        raise ValueError("incompatible width-two search")
    s = evolution.start(champion, trials)
    s.update(protocol=protocol, baseline={**DEFAULT, **s["baseline"]})
    if isinstance(runtime, dict) and "profile_mmq" in runtime:
        if protocol != POOLED or s["baseline"]["tile"] != 0:
            raise ValueError("profiled MMQ needs a native-width parent")
        s["profile_mmq"] = runtime["profile_mmq"]
    if isinstance(runtime, dict) and "profile_pair" in runtime:
        pair = runtime["profile_pair"]
        if ("profile_mmq" not in s or type(pair) is not dict or set(pair) != {"build", "panel"}
                or any(type(v) is not str or not re.fullmatch("[0-9a-f]{64}", v) for v in pair.values())
                or s["baseline"]["gather"] != 0 or s["baseline"]["triple"] != 0):
            raise ValueError("unbound paired MMQ timing protocol")
        s["profile_pair"] = pair
    if isinstance(runtime, dict):
        version = (s.get("profile_mmq") or {}).get("version")
        marked = version in (SHORT_VERSION, WAKE_VERSION, BEFORE_VERSION, PREFIX_VERSION, LIVE_VERSION)
        if marked or "short_wave" in runtime:
            if (not marked or "profile_pair" not in s or runtime.get("short_wave") != SHORT_WAVE
                    or s["baseline"]["ordered"] != 0):
                raise ValueError("unbound short-wave trial")
            s["short_wave"] = SHORT_WAVE
        if version == WAKE_VERSION or {"fifo_wake", "wake_costs"} & runtime.keys():
            if (version != WAKE_VERSION or runtime.get("fifo_wake") != FIFO_WAKE
                    or sha(encode(runtime.get("wake_costs"))) != WAKE_COST_SHA):
                raise ValueError("unbound FIFO wake feedback")
            s.update(fifo_wake=FIFO_WAKE, wake_costs=runtime["wake_costs"])
        if version in (BEFORE_VERSION, PREFIX_VERSION, LIVE_VERSION) or "before_send" in runtime:
            if (version not in (BEFORE_VERSION, PREFIX_VERSION, LIVE_VERSION) or runtime.get("before_send") != BEFORE
                    or s["baseline"]["burst"] != 0):
                raise ValueError("unbound pre-send admission")
            s["before_send"] = BEFORE
        if version in (PREFIX_VERSION, LIVE_VERSION) or "paired_prefix" in runtime:
            if version not in (PREFIX_VERSION, LIVE_VERSION) or runtime.get("paired_prefix") != PREFIX:
                raise ValueError("unbound paired prefix")
            s["paired_prefix"] = PREFIX
        if version == LIVE_VERSION or "profile_live" in runtime:
            live = runtime.get("profile_live")
            if (version != LIVE_VERSION or type(live) is not dict
                    or set(live) != {"version", "ticket", "study", "tip"}
                    or live["version"] != "live-y-recheck-v1"
                    or any(type(live[k]) is not str or not re.fullmatch("[a-f0-9]{64}", live[k])
                           for k in ("ticket", "study", "tip"))
                    or len({live["ticket"], live["study"], live["tip"]}) != 3):
                raise ValueError("unbound live panel review")
            s.update(profile_live=live, live_preflight=None)
        if "live_credit" in runtime:
            if ("profile_live" not in s or runtime["live_credit"] != ttft_feedback.LIVE_CREDIT
                    or not ttft_feedback.enabled(champion) or runtime.get("panel_feedback") != ttft_feedback.PANELS):
                raise ValueError("unbound live credit protocol")
            s["live_credit"] = ttft_feedback.LIVE_CREDIT
    if protocol == layout_policy.PROTOCOL:
        native = layout_policy.native(screen_binary)
        if (champion["hardware"]["cc"] != "8.6" or set(screen_binary) != set(layout_policy.NATIVE.values())
                or native["backend/CUDA"] == champion["binary"]["libggml-cuda.so"]):
            raise ValueError("invalid layout probe identity")
        layout = layout_policy.select(routes, parent, champion=champion, history=history)
        s.update(layout=layout, routes=routes, screen_binary=screen_binary)
    elif "layout" in s["baseline"] or any(x is not None for x in (routes, parent, screen_binary)):
        raise ValueError("layout data requires the layout protocol")
    if wave_policy.enabled(champion) and protocol == layout_policy.PROTOCOL:
        if not ttft_feedback.enabled(champion):
            raise ValueError("wave policy requires a bound history")
        if arrival_policy.enabled(champion):
            fit = arrival_policy.fit(history, active, s["baseline"], queued=arrival_policy.queued(champion))
            s["wave"] = {"version": wave_policy.VERSION, "gather": max(fit["gather_map"]), "arrival": fit}
        else:
            limit = wave_policy.admission(history, active, s["baseline"])
            s["wave"] = {"version": wave_policy.VERSION, "gather": limit}
    if isinstance(runtime, dict) and "continuation" in runtime:
        if runtime["continuation"] != CONTINUATION or not arrival_policy.enabled(champion):
            raise ValueError("unsupported continuation protocol")
        if protocol == layout_policy.PROTOCOL:
            s["wave"]["continuation"] = CONTINUATION
    panels = isinstance(runtime, dict) and "panel_feedback" in runtime
    if panels and (runtime["panel_feedback"] != ttft_feedback.PANELS or not ttft_feedback.enabled(champion)):
        raise ValueError("unsupported panel feedback")
    if isinstance(runtime, dict) and "mixed_policy" in runtime:
        if runtime["mixed_policy"] not in (mixed_policy.LEGACY, MIXED) or not panels:
            raise ValueError("unsupported mixed prefill policy")
        if protocol == layout_policy.PROTOCOL:
            if "arrival" not in s.get("wave", {}):
                raise ValueError("missing mixed queue history")
            s["wave"]["mixed"] = runtime["mixed_policy"]
            if "mixed_lead" in runtime:
                if (runtime["mixed_lead"] not in (mixed_policy.LEAD, mixed_policy.DEEP, mixed_policy.SPLIT)
                        or runtime["mixed_policy"] != MIXED
                        or runtime["mixed_lead"] == mixed_policy.SPLIT and "short_bits" not in s["layout"]):
                    raise ValueError("invalid lead measurement protocol")
                s["wave"]["lead"] = runtime["mixed_lead"]
            if "burst_counterprobe" in runtime and len(history) == 1:
                if runtime["mixed_policy"] != MIXED:
                    raise ValueError("counterprobe requires mixed throughput guards")
                burst_probe.bind(s, champion, history, runtime["burst_counterprobe"])
    if isinstance(runtime, dict) and "dual_dispatch" in runtime:
        if runtime.get("continuation") != CONTINUATION:
            raise ValueError("unsupported dual dispatch protocol")
        candidate = None
        if protocol == layout_policy.PROTOCOL:
            if "arrival" not in s.get("wave", {}):
                raise ValueError("missing dual dispatch binding")
            candidate = {"layout": s["layout"], "gather_map": s["wave"]["arrival"]["gather_map"]}
        if arrival_policy.dual_dispatch(champion, candidate):
            s["wave"]["dual"] = arrival_policy.DUAL
    if isinstance(runtime, dict) and "load_dispatch" in runtime:
        wave_policy.load_enabled(champion, None)
        if protocol == layout_policy.PROTOCOL:
            if "dual" not in s.get("wave", {}) or "counterprobe" in s["wave"]:
                raise ValueError("incompatible load search")
            s["wave"].update(load=wave_policy.LOAD, advice=runtime.get("load_advice"))
    if wave_policy.stagger_enabled(champion, None) and protocol == layout_policy.PROTOCOL:
        s["wave"]["stagger"] = runtime["stagger_prefix"]
        if runtime["stagger_dispatch"] == wave_policy.STAGGER_RETRY:
            s["wave"]["stagger_feedback"] = runtime["stagger_feedback"]
            if "join_dispatch" in runtime:
                s["wave"]["join_advice"] = runtime["join_advice"]
            if "partial_dispatch" in runtime:
                s["wave"]["partial_advice"] = runtime["partial_advice"]
            if "tail_dispatch" in runtime:
                s["wave"]["tail_advice"] = runtime["tail_advice"]
            if "odd_dispatch" in runtime:
                s["wave"]["odd"] = runtime["odd_dispatch"]
            if "odd_diagnosis" in runtime:
                s["wave"]["odd_diagnosis"] = runtime["odd_diagnosis"]
            if "packet_dispatch" in runtime:
                s["wave"]["packet_advice"] = runtime["packet_advice"]
            if "narrow_advice" in runtime:
                s["wave"]["narrow_advice"] = runtime["narrow_advice"]
            if "late_pair_dispatch" in runtime:
                s["wave"]["late_pair_advice"] = runtime["late_pair_advice"]
    if width_search:
        if not {"load", "tail_advice", "partial_advice", "dual", "stagger"} <= s.get("wave", {}).keys():
            raise ValueError("missing width-two search evidence")
        s["wave"]["width_search"] = WIDTH_SEARCH
    if ttft_feedback.enabled(champion):
        if protocol == PROTOCOL:
            raise ValueError("new latency trials require per-request arrivals")
        s["feedback"] = ttft_feedback.fit(s, active, history, panels=panels)
        if "dual" in s.get("wave", {}):
            s["feedback"]["dual_loss"] = _dual_loss(s["feedback"], history)
    if isinstance(runtime, dict) and "mixed_decode" in runtime:
        # Only the previous protocol's actual, locally qualified J8/J16 pair
        # can enter this opt-in branch. The history supplies probe shapes only.
        advice = runtime["mixed_decode"]
        if (s.get("paired_prefix") != PREFIX or protocol != POOLED or "feedback" not in s
                or s["baseline"]["rows"] != 2 or s["baseline"]["graph"] != 0
                or sha(encode(advice)) != MIXED_DECODE_SHA):
            raise ValueError("unbound mixed decode search")
        s["feedback"]["mixed_decode"] = advice
    return s


def _dual_loss(model, history):
    """Learn a width-two margin for each burst mode, from the validated local panel window."""
    panels = model["panels"]
    counts = panels["counts"]
    remaining = sum(counts)
    sums = [[0., 0.] for _ in counts]
    for row in reversed(history):
        if not remaining:
            break
        feedback = row.get("feedback")
        if row["status"] != "veto" or feedback is None or feedback["panels"]["scope"] != panels["scope"]:
            continue
        # The first three gains are width-two median TTFT, p95 TTFT and
        # output tokens/s. Only the same loss in both HTTP orders counts.
        a, b = feedback["orders"]
        losses = sums[feedback["panels"]["burst"]]
        for i in (1, 2):
            losses[i-1] += min(ttft_feedback.LIMIT, max(0., -max(a[i], b[i])))
        remaining -= 1
    return [[round(value / (ttft_feedback.PRIOR + n), 9) for value in losses]
            for losses, n in zip(sums, counts, strict=True)]


def check_late_pair(sample, *, required):
    """Validate the untimed four-request holdout for the frozen image only."""
    if not required:
        if "late_pair" in sample:
            raise ValueError("unexpected late pair holdout")
        return
    result = sample.get("late_pair")
    expected = {"full", "delayed", "checks", "caught", "pairs", "rows", "layout_calls"}
    if (type(result) is not dict or set(result) != expected
            or type(result["layout_calls"]) is not list or len(result["layout_calls"]) != 2
            or any(type(n) is not int or n < layout_policy.REGULAR_MINIMUM[2] for n in result["layout_calls"])
            or sum(result["layout_calls"]) >= 2**63
            or type(result["full"]) is not str or not re.fullmatch("[0-9a-f]{64}", result["full"])
            or result["full"] != result["delayed"]
            or any(type(result[k]) is not int or result[k] != 1 for k in ("checks", "caught"))
            or any(type(result[k]) is not list or len(result[k]) != 2 or any(
                type(v) is not int or v != n for v in result[k]) for k, n in (("pairs", 2), ("rows", 596)))):
        raise ValueError("missing or inconsistent late pair holdout")


def profile_regroup(plan):
    """Reuse the next admission only for a zero-wait, unordered burst probe."""
    return isinstance(plan, dict) and all(
        type(plan.get(k)) is int and plan[k] == v for k, v in (("burst", 1), ("ordered", 0), ("gather", 0))
    )


def _staggered_metrics(sample):
    """Keep the leading and joining clients separate in both 16-request waves."""
    waves = sample.get("staggered")
    if type(waves) is not list or len(waves) != 2:
        raise ValueError("missing staggered measurements")
    metrics = []
    for split, row in zip((2, 7), waves, strict=True):
        if (type(row) is not dict or set(row) != {"split", "release_ns", "elapsed_ns", "first_ns", "finish_ns"}
                or type(row["split"]) is not int or row["split"] != split
                or type(row["release_ns"]) is not int or type(row["elapsed_ns"]) is not int
                or not 0 < row["release_ns"] < row["elapsed_ns"] < 120_000_000_000
                or any(type(row[k]) is not list or len(row[k]) != 16 for k in ("first_ns", "finish_ns"))):
            raise ValueError("invalid staggered wave")
        first, finish, release = row["first_ns"], row["finish_ns"], row["release_ns"]
        if (any(type(t) is not int or type(end) is not int or not 0 < t <= end
                for t, end in zip(first, finish, strict=True))
                or not min(first[:split]) < release < max(finish[:split])
                or max(max(finish[:split]), release + max(finish[split:])) != row["elapsed_ns"]):
            raise ValueError("inconsistent staggered timestamps")
        # For both cohorts the nearest-rank p95 is the slowest request.
        for cohort in (slice(split), slice(split, None)):
            metrics.append((median(first[cohort]), max(first[cohort]),
                            median(finish[cohort]), max(finish[cohort]), row["elapsed_ns"]))
    return metrics


def _staggered_cost(sample, control):
    """Penalize a loss in either cohort, even if an earlier group is faster."""
    costs = []
    for own, base in zip(_staggered_metrics(sample), _staggered_metrics(control), strict=True):
        first, tail, finish, last, elapsed = [math.log(a / b) for a, b in zip(own, base, strict=True)]
        delay = .4 * first + .3 * tail + .1 * finish + .1 * last + .1 * elapsed
        costs.append(delay + max(0., first, tail, finish, last, elapsed))
    return max(costs)


def short_metrics(sample):
    """Keep the two cold requests separate from staggered arrivals and copy pairs."""
    rows = sample.get("short_wave")
    if (type(rows) is not list or len(rows) != 2 or any(
            type(row) is not list or len(row) != 3 or any(type(v) is not int for v in row)
            or row[0] != length or not 0 < row[1] <= row[2] < 120_000_000_000
            for row, length in zip(rows, (26, 55), strict=True))):
        raise ValueError("invalid short-wave measurements")
    first = [row[1] for row in rows]
    return median(first), max(first), max(row[2] for row in rows)


def _short_cost(sample, control):
    # Shorter first can hide a regression on the later response. Also charge
    # the maximum time to first token and the slowest completion independently.
    mid, last, end = [math.log(t / base) for t, base in
                      zip(short_metrics(sample), short_metrics(control), strict=True)]
    return .5 * mid + .3 * last + .2 * end + max(0., mid, last, end)


def check_sample(sample, reference=None):
    counts = ("pairs", "triples", "bursts", "fallback", "compact")
    fields = {*TIMES, *counts, "digest"}
    mixed = isinstance(sample, dict) and "mixed" in sample
    panel = fields | {"mixed", "first_ms", "execution"}
    allowed = (panel, panel | {"late_pair"}) if mixed else (
        fields, fields | {"first_ms"}, fields | {"first_ms", "execution"}, fields | {"first_ms", "staggered"},
        fields | {"first_ms", "staggered", "short_wave"},
        fields | {"first_ms", "staggered", "short_wave", "prefix_dispatch"})
    if (type(sample) is not dict or set(sample) not in allowed
            or type(sample["digest"]) is not str or not re.fullmatch("[0-9a-f]{64}", sample["digest"])
            or any(type(sample[k]) is not int for k in counts)
            or not mixed and (sample["pairs"], sample["triples"]) not in ((42, 0), (16, 16))
            or sample["bursts"] not in (0, 4) or sample["fallback"] or not 92 <= sample["compact"] <= 1104
            or any(type(sample[k]) is not list or len(sample[k]) != 10
                   or any(type(t) not in (float, int) or not 0 < t < 120000 for t in sample[k]) for k in TIMES)
            or any(p > q or q > end or d > end for p, q, end, d in zip(*(sample[k] for k in TIMES), strict=True))):
        raise ValueError("invalid first-token probe")
    if mixed:
        mixed_policy.check(sample)
        if "late_pair" in sample:
            check_late_pair(sample, required=True)
    if "first_ms" in sample:
        _check_firsts(sample)
    if "staggered" in sample:
        _staggered_metrics(sample)
    if "short_wave" in sample:
        short_metrics(sample)
    if "prefix_dispatch" in sample and (
            encode(sample["prefix_dispatch"]) != encode({"steps": 1, "j8": 78, "j16": 0})
            or sample["bursts"] != 4 or sample["short_wave"][0][1] >= sample["short_wave"][1][1]):
        raise ValueError("invalid paired prefix execution")
    if reference and ("short_wave" in sample) != ("short_wave" in reference):
        raise ValueError("mixed short-wave timing protocols")
    if reference and ("staggered" in sample) != ("staggered" in reference):
        raise ValueError("mixed staggered timing protocols")
    if reference and not mixed_policy.matches(sample, reference):
        raise ValueError("mixed probe changed output or failed greedy comparison")
    if reference and ("first_ms" in reference) != ("first_ms" in sample):
        raise ValueError("mixed first-token protocols")
    if reference and (sample["digest"], sample["compact"]) != (reference["digest"], reference["compact"]):
        raise ValueError("latency probe changed output or compact dispatch")


def _check_firsts(sample):
    groups = sample["first_ms"]
    if type(groups) is not list or len(groups) != 10:
        raise ValueError("missing request timings")
    for pos, width in enumerate((2, 2, 4, 4, 8, 8, 16, 16, 16, 16)):
        values = groups[pos]
        if (type(values) is not list or len(values) != width
                or any(type(t) not in (int, float) or not 0 < t <= sample["elapsed"][pos] for t in values)
                or values != sorted(values) or median(values) != sample["prefill"][pos]
                or values[math.ceil(.95 * width) - 1] != sample["p95"][pos]):
            raise ValueError("inconsistent per-request first-token timings")


def pooled(sample):
    """Match the relative load frequencies of the HTTP benchmark on disjoint prompts.

    Reweight the two samples for each regular width, excluding the mixed
    quality panel. Reweighting does not create independent observations.
    """
    _check_firsts(sample)
    values = sorted(t for group, weight in zip(sample["first_ms"][:8], (2, 2, 2, 2, 2, 2, 1, 1), strict=True)
                    for t in group for _ in range(weight))
    return median(values), values[math.ceil(.95 * len(values)) - 1]


def check_dispatch(sample, plan):
    check_sample(sample)
    if "odd_triple" in plan:
        evolution.validate(plan)
    layout_policy.short_execution(sample, plan)
    if "mixed" in sample:
        mixed_policy.check(sample, "odd" if "odd_triple" in plan else plan.get("short", 2))
        expected = {1: [1, 1], 2: [0, 1], 3: [1, 0]}.get(plan.get("lead"))
        if sample["mixed"].get("leads") != expected:
            raise ValueError("lead trial counters differ from plan")
    elif "short" in plan or "lead" in plan:
        raise ValueError("missing mixed dispatch evidence")
    if sample["triples"] != 16 * plan["triple"] or sample["bursts"] != 4 * plan["burst"]:
        raise ValueError("timed admission or triple prefill did not follow plan")


def _key(plan):
    evolution.validate(plan)
    # Different input files and parent IDs cannot turn the same CUDA code into a new trial.
    waits = plan.get("gather_map", [plan["gather"]]*len(arrival_policy.DEPTHS))
    return tuple(plan[k] for k in DEFAULT) + (plan.get("layout", {}).get("sha256", ""),
                                             tuple(plan.get("stripe_map", ())), tuple(waits), plan.get("short", 2),
                                             plan.get("lead", 0), plan.get("bins", 0), plan.get("cohort", 0),
                                             plan.get("join", 0), plan.get("odd_triple", 0))


def _cost(sample, ref):
    # Compare like waves, never combine a fast single co-user with a slow wide baseline.
    def avg(data, field, pos):
        return mean(data[field][pos:pos+2])

    first, tails, total = [], [], []
    for pos in range(0, 10, 2):
        for ratios, field in ((first, "prefill"), (tails, "p95")):
            ratios.append(math.log(avg(sample, field, pos) / avg(ref, field, pos)))
        if pos < 8:
            # Measured 12-token run plus 108 steady-state steps. Search estimate only.
            trial, parent = (avg(x, "elapsed", pos) + 108 * avg(x, "decode", pos) for x in (sample, ref))
            total.append(math.log(trial / parent))
    # Median and tail get 70% of the weight. Penalize the worst latency regression
    # as well as insufficient long-decode progress and per-width slowdowns.
    speed = mean(total)
    latency = .42 * mean(first) + .28 * mean(tails)
    if "first_ms" in ref:
        p, q = (math.log(a / b) for a, b in zip(pooled(sample), pooled(ref), strict=True))
        # The median of an arrival mix can move opposite to the mean of its
        # individual wave medians. Keep width and mixed-wave penalties too.
        latency = .30 * p + .20 * q + .12 * mean(first) + .08 * mean(tails)
        latency += .60 * max(0., p - math.log(.99)) + .25 * max(0., q)
    return round(latency + .30 * speed
                 + .25 * max(0., *first, *tails) + .25 * max(0., *total)
                 + .65 * max(0., speed + math.log(1.02)), 9)


def _dual_penalty(screen, samples, controls, plan):
    """Preserve both two-request waves even when a faster wave masks a loss in the mean."""
    if "dual" not in screen.get("wave", {}):
        return 0.
    tail, speed = screen["feedback"]["dual_loss"][plan["burst"]]
    worst = 0.
    for i in (0, 1):
        # Project the same 120-token copy as the general screen. This
        # estimates throughput at fixed output length only for ranking.
        def duration(row, pos=i):
            return row["elapsed"][pos] + 108 * row["decode"][pos]

        p95 = max(s["p95"][i] for s in samples) / min(c["p95"][i] for c in controls)
        elapsed = max(map(duration, samples)) / min(map(duration, controls))
        worst = max(worst, math.log(p95) + tail, math.log(elapsed) + speed)
    return worst


def _wake_penalty(screen, plan):
    """Discount a measured loss on a previous host as local evidence grows."""
    if "wake_costs" not in screen or not plan:
        return 0.
    for stripe, packed, burst, ppm in screen["wake_costs"]:
        if (stripe, packed, burst) == (plan["stripe"], plan["packed"], plan["burst"]):
            repeats = sum(row["plan"] == plan and "sample" in row for row in screen["rows"])
            return math.log1p(ppm / 1_000_000) / (1 + repeats)
    return 0.


def _score(screen, samples, controls, *, plan=None):
    # Different widths can regress on different repeats, even with equal overall scores.
    worst = max(_cost(sample, control) for sample in samples for control in controls)
    penalty = ttft_feedback.penalty(screen.get("feedback"), samples, controls, burst=(plan or {}).get("burst"), plan=plan)
    if "profile_pair" in screen:
        # The 2+14 and 7+9 completions have matched answers. Their timings
        # only affect nomination. The original HTTP gates are unchanged.
        worst += .5 * max(_staggered_cost(s, c) for s in samples for c in controls)
    if "short_wave" in screen:
        worst += max(_short_cost(s, c) for s in samples for c in controls)
        # Two-client copy throughput also regressed repeatedly. Compare
        # each measured repeat with both parents, not a pooled average.
        worst += max(0., *(math.log((s["elapsed"][i] + 108 * s["decode"][i]) /
                                    (c["elapsed"][i] + 108 * c["decode"][i]))
                           for s in samples for c in controls for i in (0, 1)))
    if "short_bits" in screen.get("layout", {}):
        # Include the two staggered waves when choosing the anchor as well
        # as in the final short-cap search. No direct score grants a pass.
        worst += 0.5 * mixed_policy.rank(samples, controls)
    penalty += tail_policy.penalty(screen, samples, controls)
    return round(worst + penalty + _dual_penalty(screen, samples, controls, plan) + _wake_penalty(screen, plan), 9)


def _mixed_score(screen, samples, refs, plan):
    cost = mixed_policy.rank(samples, refs)
    cost += ttft_feedback.penalty(screen["feedback"], samples, refs, burst=plan["burst"])
    cost += tail_policy.penalty(screen, samples, refs)
    return round(cost + _dual_penalty(screen, samples, refs, plan), 9)


def _matching(row, ref):
    sample = row.get("sample")
    return (sample and mixed_policy.matches(sample, ref)
            and (sample["digest"], sample["compact"]) == (ref["digest"], ref["compact"]))


def _design(screen):
    base = screen["baseline"]
    options = OPTIONS
    if "profile_mmq" in screen:
        # Keep the J8 launch that was actually qualified. A forced tile
        # bypasses it and a triple can change the routed kernel family.
        options = {k: v for k, v in OPTIONS.items() if k not in ("tile", "triple")}
        if "short_wave" in screen:
            # Global ordered delivery would also change the wider waves.
            options.pop("ordered")
    if "layout" in screen:
        # Changing J or splitting into triples can route around the fused J=16 kernel.
        # The HTTP policy stays fixed within a direct search.
        limit = screen.get("wave", {}).get("gather", 0)
        anchor = dict(base, tile=0, stripe=8, gather=limit, triple=0, layout=screen["layout"])
        anchor.pop("lead", None)
        anchor.pop("stripe_map", None)
        anchor.pop("gather_map", None)
        if "arrival" in screen.get("wave", {}):
            anchor["gather_map"] = list(screen["wave"]["arrival"]["gather_map"])
        options = {k: v for k, v in OPTIONS.items() if k not in ("tile", "triple")}
    else:
        # A paid HTTP queue wait is invisible to a direct probe. Keep the
        # incumbent's zero delay throughout the dual MMQ search.
        gather = 0 if "profile_pair" in screen else (2, 0, 4)[sum("triple" in p for p in screen["tried"]) % 3]
        anchor = dict(base, stripe=8, gather=gather)
        if "before_send" in screen:
            # HTTP joins are invisible to the direct probe. Measure the
            # incumbent twice, then rank only plans that can drain the FIFO.
            anchor["burst"] = 1
            options["burst"] = (1,)
    # First measure a change to the decode layout, then one edit at a time around it.
    seeds = [base, anchor] + [dict(anchor, **{k: v}) for k, vs in options.items()
                            for v in vs if anchor[k] != v]
    advice = screen.get("feedback", {}).get("mixed_decode")
    if advice is not None:
        # Keep every ordinary probe and both repeats. Only vary MMVQ rows
        # around the historical first-wave nomination, holding MMQ fixed.
        if screen.get("paired_prefix") != PREFIX or sha(encode(advice)) != MIXED_DECODE_SHA:
            raise ValueError("unbound mixed decode search")
        proposal = advice["proposal"]
        probe = dict(anchor, stripe=proposal["stripe"], packed=proposal["packed"])
        seeds.extend(dict(probe, rows=count) for count in proposal["rows"])
    unique = {}
    for plan in seeds:
        unique.setdefault(_key(plan), plan)
    pool = [dict(anchor, **dict(zip(options, values, strict=True)))
            for values in itertools.product(*options.values())]
    return list(unique.values()), pool


def _propose(screen, pool):
    rows = screen["rows"]
    ref = rows[0]["sample"]
    known = {_key(p) for p in screen["tried"] if "triple" in p}
    known.update(_key(r["plan"]) for r in rows)
    costs = [(row["plan"], _score(screen, [row["sample"]], [ref], plan=row["plan"]))
             for row in rows if _matching(row, ref)]
    # Invalid output or failed greedy checks cannot supply a favorable cost.
    # Require each individual setting to have succeeded before composing it.
    axes = (*OPTIONS, "rows") if "mixed_decode" in screen.get("feedback", {}) else OPTIONS
    scores = []
    for candidate in pool:
        if _key(candidate) in known:
            continue
        if any(not any(p[k] == candidate[k] for p, _ in costs) for k in axes):
            continue
        distance = [(sum(p[k] != candidate[k] for k in axes), y) for p, y in costs]
        weight = sum(.25 ** d for d, _ in distance)
        estimate = sum((.25 ** d) * y for d, y in distance) / (.08 + weight)
        scores.append((round(estimate - .004 / (1 + weight), 8), _key(candidate), candidate))
    return min(scores)[2] if scores else None


def _rank(screen, n):
    """Bracket the discovery round with a second parent, then remeasure two finalists."""
    rows = screen["rows"]
    ref = rows[0]["sample"]
    later = rows[n].get("sample")
    check_sample(later, ref)
    excluded = {_key(screen["baseline"]), *(_key(p) for p in screen["tried"] if "triple" in p)}
    scores = []
    for row in rows[1:n]:
        plan = row["plan"]
        if _key(plan) in excluded or not _matching(row, ref):
            continue
        score = _score(screen, [row["sample"]], [ref, later], plan=plan)
        scores.append((score, _key(plan), plan))
    return sorted(scores)[:2]


def _continuation(screen):
    """Keep the qualified mixed launch while varying only the learned HTTP wait."""
    wave, base = screen["wave"], screen["baseline"]
    if wave.get("continuation") != CONTINUATION or len(set(base.get("stripe_map", ()))) < 2:
        return None
    waits = wave["arrival"]["gather_map"]
    # A different generated kernel is already an independent search axis.
    # Bind this proposal to the current winner, never to its own predecessor.
    if "gather_map" not in base or base["layout"]["sha256"] != screen["layout"]["sha256"]:
        return None
    return dict(base, layout=dict(screen["layout"]), stripe_map=list(base["stripe_map"]),
                gather_map=list(waits), gather=max(waits))


def _load_design(screen):
    """Historical wins affect order only. Measure each setting twice on this device."""
    wave = screen["wave"]
    hints = (wave.get("advice") or {}).get("loads", {}).values()

    def priority(key, values):
        return sorted(values, key=lambda v: -sum(row[key] == v for row in hints))

    waits = wave["arrival"]["gather_map"]
    template = dict(DEFAULT, layout=screen["layout"], gather=max(waits), gather_map=waits, burst=1)
    return [dict(template, packed=p, stripe_map=[stripe] * len(wave_policy.COLUMNS))
            for stripe in priority("stripe", (8, 16, 32)) for p in priority("packed", (0, 1))]


def stagger_active(plan, sample):
    """A placement without direct activation is ineligible for nomination."""
    panel = sample["mixed"]
    extra = panel.get("stagger", {})
    if "odd_triple" in plan:
        counts = panel.get("odd_triples")
        return (type(counts) is list and counts == [0, 1] and all(type(v) is int for v in counts)
                and extra.get("split") == 7 and type(extra.get("odd_triples")) is int and extra["odd_triples"] == 1)
    if "join" in plan:
        return panel.get("join_steps") == [0, 1] and extra.get("joined") == 1
    if "cohort" in plan:
        return (extra.get("split") == plan["cohort"] and extra.get("deferred") == 1
                and panel.get("deferrals") == [0, 0])
    if "bins" in plan:
        return panel.get("bin_moves") == [1, 1] and (not extra or extra.get("moves") == 1)
    return True


def _load_expand(screen):
    """Bracket discovery with the frozen incumbent. Only an HTTP trial can promote."""
    rows, base = screen["rows"], screen["baseline"]
    grid = _load_design(screen)
    # A descendant may inherit a grid already in the design. Its baseline
    # must be measured only on the frozen parent, never on a new image.
    grid = [p for p in grid if p != base]
    order = [base, *grid, *reversed(grid), base]
    if len(rows) < len(order):
        return order[len(rows)], None
    controls = [rows[0], rows[len(order) - 1]]
    refs = [r["sample"] for r in controls]
    check_sample(refs[1], refs[0])
    tried = {_key(base), *(_key(p) for p in screen["tried"] if "triple" in p)}

    def observe(plan):
        repeats = [r for r in rows if r["plan"] == plan]
        if len(repeats) < 2:
            return None
        if len(repeats) != 2 or not all(_matching(r, refs[0]) for r in repeats):
            return []
        samples = [r["sample"] for r in repeats]
        if not all(stagger_active(plan, s) for s in samples):
            return []
        return samples

    def score(plan, samples):
        return _score(screen, samples, refs, plan=plan), _key(plan), plan

    def improves(plan, samples, prior):
        return (mixed_policy.protects_decode(samples, prior, refs)
                and _mixed_score(screen, samples, refs, plan) < _mixed_score(screen, prior, refs, plan))

    def slower_two(repetitions):
        return max(mean(s["decode"][:2]) for s in repetitions)

    def protects_two(anchor, variant, samples):
        prior = observe(anchor)
        if not (tail_policy.protects_narrow(anchor["stripe_map"], variant["stripe_map"], samples, prior)
                and mixed_policy.protects_decode(samples, prior, refs)
                and mixed_policy.rank(samples, refs) <= mixed_policy.rank(prior, refs)
                and _mixed_score(screen, samples, refs, variant) <= _mixed_score(screen, prior, refs, anchor)):
            return False
        # A faster mean over two distinct prompts can conceal a slower tail
        # or a slower 120-token projection for one of them.
        for i in (0, 1):
            for key in ("p95", "decode"):
                if max(s[key][i] for s in samples) > max(s[key][i] for s in prior):
                    return False
            if max(s["elapsed"][i] + 108 * s["decode"][i] for s in samples) > max(
                    s["elapsed"][i] + 108 * s["decode"][i] for s in prior):
                return False
        return True

    # Include the uniform launches as independently measured challengers.
    # A synthesized combination has to be tested afresh, even when each
    # individual width beat both controls in the short decode probe.
    finalists = []
    isolated = {}
    retry = "stagger_feedback" in screen["wave"]
    join = "join_advice" in screen["wave"]
    partial = "partial_advice" in screen["wave"]
    tail = "tail_advice" in screen["wave"]
    odd = "odd" in screen["wave"]
    narrow = "packet_advice" in screen["wave"] or "narrow_advice" in screen["wave"]
    for packed in (0, 1):
        group = [p for p in grid if p["packed"] == packed]
        pairs = {p["stripe_map"][0]: observe(p) for p in group}
        mapping = wave_policy.combine(pairs, controls)
        if any(mapping) and group:
            variant = dict(group[0], stripe_map=mapping)
            if variant not in group:
                group.append(variant)
        if retry and not join and not partial and group:
            extra = wave_policy.supported_map(pairs, controls, screen["wave"]["advice"],
                                              [p["stripe_map"] for p in group])
            if extra:
                isolated[packed] = extra
        valid = []
        for plan in group:
            if _key(plan) in tried:
                continue
            samples = observe(plan)
            if samples is None:
                return plan, None
            if samples:
                valid.append(score(plan, samples))
        if valid:
            finalist = min(valid)
            finalists.append(finalist)
            # Spend one probe pair on the affected width. The other
            # columns keep their actual settings from the local finalist.
            if narrow:
                # The four probes freed by the failed triple now isolate
                # one column per packing mode using only these local timings.
                anchor = finalist[2]
                excluded = [p["stripe_map"] for p in group]
                # A prior HTTP attempt on the weaker column must not
                # consume the other column's only remaining probe pair.
                for column in (0, 1):
                    restored = anchor["stripe_map"].copy()
                    restored[column] = 0
                    if any(restored) and _key(dict(anchor, stripe_map=restored)) in tried:
                        excluded.append(restored)
                extra = tail_policy.countermap(anchor, observe(anchor), refs, excluded)
                if extra:
                    isolated[packed] = extra
            elif partial and not odd:
                mapping = finalist[2]["stripe_map"].copy()
                index = 1 if tail else 0
                original = mapping[index]
                mapping[index] = 0
                if original and any(mapping) and all(p["stripe_map"] != mapping for p in group):
                    isolated[packed] = mapping

    choices = list(finalists)
    stagger = screen["wave"].get("stagger")
    alternatives = [{"bins": 1}]
    if odd:
        # Replace the optional width-four map only. Keep both controls,
        # two repetitions per packing mode and both no-burst probes.
        alternatives.append({"odd_triple": 1})
    if join:
        # Reuse the optional map's two probes per packing mode. Keep both
        # fixed splits, the learned split and the no-burst pair in budget.
        alternatives.append({"join": 1})
    if stagger is not None and not retry:
        alternatives.append({"cohort": stagger})
    for _, _, anchor in finalists:
        # A failed pairing policy yields its two probes to one new column
        # map. Keep both fixed waves, the extra split and both burst modes.
        actions = alternatives.copy()
        if anchor["packed"] in isolated:
            actions.append({"stripe_map": isolated[anchor["packed"]]})
        for action in actions:
            variant = dict(anchor, **action)
            if _key(variant) in tried:
                continue
            samples = observe(variant)
            if samples is None:
                return variant, None
            if samples and narrow and "stripe_map" in action:
                if not tail_policy.protects_narrow(anchor["stripe_map"], variant["stripe_map"], samples,
                                                   observe(anchor)):
                    continue
            elif samples and partial and "stripe_map" in action:
                guard = tail_policy.slowest_four if tail else slower_two
                if guard(samples) >= guard(observe(anchor)):
                    continue
            if samples and improves(variant, samples, observe(anchor)):
                choices.append(score(variant, samples))
    if not choices:
        return None, None
    restored_two = {}
    if screen["wave"].get("width_search") == WIDTH_SEARCH:
        # Preserve the full legacy discovery, bins and four-off pairs. Only
        # spare slots may test width two. Reserve a matched no-burst pair
        # for each surviving packing mode, even when a new map wins.
        reserved = 2 * len(finalists)
        for _, _, anchor in finalists:
            two, four, eight = anchor["stripe_map"]
            if not two or not (four or eight):
                continue
            variant = dict(anchor, stripe_map=[0, four, eight])
            if _key(variant) in tried:
                continue
            samples = observe(variant)
            if samples is None:
                pending = 2 - sum(r["plan"] == variant for r in rows)
                if len(rows) + pending + reserved <= 30:
                    return variant, None
            elif samples and protects_two(anchor, variant, samples):
                restored_two[_key(variant)] = anchor
                choices.append(score(variant, samples))
    best = min(choices)
    # Keep a no-burst counterprobe on each finalist, without reusing any
    # timings from prior HTTP trials. The other flags remain identical.
    counters = choices
    if stagger is not None:
        # Bound this screen to 30 probes. Keep one matched no-burst pair
        # per packing mode, on that mode's strongest eligible admission.
        counters = [min(c for c in choices if c[2]["packed"] == packed)
                    for packed in sorted({c[2]["packed"] for c in choices})]
    for _, _, anchor in counters:
        variant = dict(anchor, burst=0)
        if _key(variant) in tried:
            continue
        samples = observe(variant)
        if samples is None:
            return variant, None
        if (samples and restored_two and _key(anchor) in restored_two
                and not protects_two(restored_two[_key(anchor)], variant, samples)):
            continue
        if samples and improves(variant, samples, observe(anchor)):
            best = min(best, score(variant, samples))
    return None, best[2]


def _expand(screen):
    if "load" in screen.get("wave", {}):
        return _load_expand(screen)
    if "counterprobe" in screen.get("wave", {}):
        return burst_probe.expand(screen, check_sample)
    initial, pool = _design(screen)
    rows = screen["rows"]
    if len(rows) < len(initial):
        return initial[len(rows)], None
    n = len(initial)
    while n < len(initial) + EXTRA:
        proposal = _propose(dict(screen, rows=rows[:n]), pool)
        if proposal is None:
            break
        if len(rows) == n:
            return proposal, None
        n += 1
    if len(rows) == n:
        return screen["baseline"], None
    finalists = _rank(screen, n)
    repeated = rows[n+1:]
    if len(repeated) < len(finalists):
        return finalists[len(repeated)][2], None
    valid = []
    for (_, key, plan), repeat in zip(finalists, repeated[:len(finalists)], strict=True):
        if _matching(repeat, rows[0]["sample"]):
            first = next(row["sample"] for row in rows[1:n] if row["plan"] == plan)
            cost = _score(screen, [first, repeat["sample"]], [rows[0]["sample"], rows[n]["sample"]], plan=plan)
            valid.append((cost, key, plan))
    if "wave" in screen:
        # Probe each distinct mixed launch twice. A synthesized map may
        # already match the continuation. These probes cannot time an
        # HTTP wait and only nominate a plan for the paired worker trial.
        boundary = n + 1 + len(finalists)
        controls = [rows[0], rows[n]]
        observations = rows[:boundary]
        if screen["wave"].get("mixed") == MIXED:
            # Even an unselected probe can affect the synthesized CUDA map.
            # Do not let a wrong staggered answer contribute a decode time.
            observations = [r for r in observations if _matching(r, controls[0]["sample"])]
        hybrid = wave_policy.synthesize(observations, min(valid)[2], controls) if valid else None
        seen = {_key(screen["baseline"]), *(_key(p) for p in screen["tried"] if "triple" in p)}
        for candidate in (hybrid, _continuation(screen)):
            if candidate is None:
                continue
            key = _key(candidate)
            if key in seen:
                continue
            seen.add(key)
            trials = rows[boundary:boundary+2]
            if len(trials) < 2:
                return candidate, None
            if all(_matching(r, rows[0]["sample"]) for r in trials):
                cost = _score(screen, [r["sample"] for r in trials], [r["sample"] for r in controls], plan=candidate)
                valid.append((cost, key, candidate))
            boundary += 2
        if valid and "mixed" in screen["wave"]:
            return _short_search(screen, min(valid)[2], boundary, controls)
    return None, min(valid)[2] if valid else None


def _short_search(screen, anchor, boundary, controls):
    """Measure only a change of short prefill cap on the winning decode configuration."""
    rows = screen["rows"]
    ref = controls[0]["sample"]
    refs = [row["sample"] for row in controls]
    used = {_key(screen["baseline"]), *(_key(p) for p in screen["tried"] if "triple" in p)}
    choices = []
    for cap in mixed_policy.GROUPS:
        plan = dict(anchor)
        plan.pop("lead", None)
        plan.pop("short", None)
        if cap > 2:
            plan["short"] = cap
        if _key(plan) in used:
            continue
        if plan == anchor:
            repeats = [r for r in rows[:boundary] if r["plan"] == plan]
        else:
            repeats = rows[boundary:boundary+2]
            if len(repeats) < 2:
                return plan, None
            boundary += 2
        if len(repeats) != 2 or not all(_matching(r, ref) for r in repeats):
            continue
        samples = [r["sample"] for r in repeats]
        choices.append((_mixed_score(screen, samples, refs, plan), _key(plan), plan))
    # When wider groups change answers, keep the same decode kernel and
    # compare the two admission modes. Reuse an existing sample only once.
    if (screen["wave"]["mixed"] == MIXED and len(choices) == 1
            and "short" not in choices[0][2]):
        cost, _, pair = choices[0]
        alternative = dict(pair, burst=1 - pair["burst"])
        if _key(alternative) not in used:
            observed = [r for r in rows if r["plan"] == alternative]
            if len(observed) < 2:
                return alternative, None
            if len(observed) == 2 and all(_matching(r, ref) for r in observed):
                samples = [r["sample"] for r in observed]
                previous = [r["sample"] for r in rows if r["plan"] == pair]
                value = _mixed_score(screen, samples, refs, alternative)
                if value < cost and mixed_policy.protects_decode(samples, previous, refs):
                    choices = [(value, _key(alternative), alternative)]
    if not choices:
        return None, None
    cost, _, plan = min(choices)
    if "lead" in screen["wave"] and "short" not in plan:
        return _lead_search(screen, plan, cost, refs, used)
    return None, plan


def _lead_search(screen, plan, cost, refs, used):
    """Keep decode fixed and vary admission for partially arrived short prompts."""
    rows = screen["rows"]
    mode = 1
    while mode:
        lead = dict(plan, lead=mode)
        if _key(lead) in used:
            break
        observed = [r for r in rows if r["plan"] == lead]
        if len(observed) < 2:
            return lead, None
        if len(observed) == 2 and all(_matching(r, refs[0]) for r in observed):
            samples = [r["sample"] for r in observed]
            previous = [r["sample"] for r in rows if r["plan"] == plan]
            value = _mixed_score(screen, samples, refs, lead)
            if value < cost and mixed_policy.protects_decode(samples, previous, refs):
                return None, lead
        # Only the first two repeats may nominate one narrower mode. The
        # combined digest alone cannot identify which split to preserve.
        mode = _followup(observed, refs[0], screen["wave"]["lead"]) if mode == 1 else None
    return None, plan


def _followup(observed, reference, protocol):
    if protocol not in (mixed_policy.DEEP, mixed_policy.SPLIT) or len(observed) != 2:
        return None
    choices = {_matching_split(row["sample"], reference) for row in observed}
    if choices == {1}:
        return 2
    if choices == {0} and protocol == mixed_policy.SPLIT:
        return 3
    return None


def _matching_split(sample, reference):
    panel = sample["mixed"]
    parts = panel.get("split_digests")
    ref = reference["mixed"].get("split_digests")
    if (parts is None or ref is None or not panel["greedy"] or not reference["mixed"]["greedy"]
            or panel["digest"] == reference["mixed"]["digest"]
            or (sample["compact"], sample["digest"]) != (reference["compact"], reference["digest"])):
        return None
    matched = [i for i in range(2) if parts[i] == ref[i]]
    return matched[0] if len(matched) == 1 else None


def next_plan(screen):
    return _expand(screen)[0]


def winner(screen):
    return _expand(screen)[1]


def validate_screen(screen, plan, champion, *, history=None):
    """Regenerate the entire ordered experiment on CPU from the bound parent."""
    if type(screen) is not dict:
        raise ValueError("missing latency screen")
    specialized = "layout" in plan
    if specialized != (screen.get("protocol") == layout_policy.PROTOCOL):
        raise ValueError("layout search protocol mismatch")
    extra = ({"routes": screen["routes"], "parent": plan["layout"]["parent"],
              "screen_binary": screen["screen_binary"]} if specialized else {})
    if ttft_feedback.enabled(champion):
        if type(screen.get("feedback")) is not dict:
            raise ValueError("missing latency feedback")
        extra.update(active=screen["feedback"].get("parent"), history=history)
    replay = start(champion, [], protocol=screen.get("protocol"), **extra)
    if any(encode(replay.get(k)) != encode(screen.get(k))
           for k in ("profile_mmq", "profile_pair", "short_wave", "fifo_wake", "wake_costs", "before_send",
                     "paired_prefix", "profile_live", "live_credit")) or ("live_credit" in screen) != ("live_credit" in replay):
        raise ValueError("profile panel identity changed")
    if "profile_live" in replay:
        if type(screen.get("live_preflight")) is not dict:
            raise ValueError("missing live preflight")
        replay["live_preflight"] = screen["live_preflight"]
    if encode(replay.get("wave")) != encode(screen.get("wave")):
        raise ValueError("wave policy differs from verified history")
    if encode(replay.get("feedback")) != encode(screen.get("feedback")):
        raise ValueError("latency feedback differs from verified history")
    if specialized and encode(replay["layout"]) != encode(screen["layout"]):
        raise ValueError("layout was not selected by routing evidence")
    mixed = "mixed" in replay.get("wave", {})
    limit = 26 if replay.get("wave", {}).get("mixed") == MIXED else 24 if mixed else 20
    if "lead" in replay.get("wave", {}):
        limit += 4 if replay["wave"]["lead"] in (mixed_policy.DEEP, mixed_policy.SPLIT) else 2
    if (screen.keys() != replay.keys()
            or type(screen["rows"]) is not list or not 1 <= len(screen["rows"]) <= limit
            or type(screen["tried"]) is not list or screen["champion"] != sha(encode(champion))
            or encode(screen["baseline"]) != encode(replay["baseline"])):
        raise ValueError("unbound first-token search")
    for previous in screen["tried"]:
        evolution.validate(previous)
    if len({encode(p) for p in screen["tried"]}) != len(screen["tried"]):
        raise ValueError("duplicate attempt")
    replay["tried"] = screen["tried"]
    for row in screen["rows"]:
        if (type(row) is not dict or set(row) not in ({"plan", "sample"}, {"plan", "error"})
                or type(row["plan"]) is not dict or encode(row["plan"]) != encode(next_plan(replay))):
            raise ValueError("first-token search diverged")
        if "sample" in row:
            check_late_pair(row["sample"], required=False)
            check_dispatch(row["sample"], row["plan"])
            diagnose = "odd_triple" in row["plan"] and "odd_diagnosis" in replay.get("wave", {})
            if ("diagnosis" in row["sample"].get("mixed", {})) != diagnose:
                raise ValueError("unbound odd holdout diagnosis")
            split = row["sample"].get("mixed", {}).get("stagger", {}).get("split")
            if split != replay.get("wave", {}).get("stagger"):
                raise ValueError("missing or unexpected observed split")
            if mixed and (("split_digests" in row["sample"].get("mixed", {}))
                          != (replay["wave"].get("lead") in (mixed_policy.DEEP, mixed_policy.SPLIT))):
                raise ValueError("unbound split fingerprints")
            if (("staggered" in row["sample"]) != ("profile_pair" in replay)
                    or ("short_wave" in row["sample"]) != ("short_wave" in replay)
                    or ("prefix_dispatch" in row["sample"]) != (
                        "paired_prefix" in replay and row["plan"] != replay["baseline"])
                    or ("short_wave" in replay and row["plan"] != replay["baseline"]
                        and row["sample"]["short_wave"][0][1] >= row["sample"]["short_wave"][1][1])
                    or ("first_ms" in row["sample"]) != (screen["protocol"] != PROTOCOL)
                    or ("execution" in row["sample"]) != specialized
                    or ("mixed" in row["sample"]) != mixed
                    or (mixed and replay["wave"]["mixed"] == mixed_policy.LEGACY
                        and row["sample"]["triples"])):
                raise ValueError("wrong latency measurement protocol")
            if specialized:
                binary = (champion["binary"] if row["plan"] == replay["baseline"]
                          else screen["screen_binary"])
                layout_policy.execution(row["sample"], row["plan"], binary)
        elif specialized or row["plan"] == replay["baseline"] or type(row["error"]) is not str or not row["error"]:
            raise ValueError("missing first-token control or failure")
        replay["rows"].append(row)
    if next_plan(replay) is not None or encode(winner(replay)) != encode(plan):
        raise ValueError("incomplete or misranked first-token search")
