"""Bind one routed Q4_K proposal to a local parent and the inputs that selected it."""

from __future__ import annotations

import itertools
import math

from . import (
    arrival_policy,
    expert_layout,
    layout_codegen,
    mixed_policy,
    ttft_feedback,
    wave_policy,
)
from ._experience_store import DIGEST, encode, sha

PROTOCOL = "ttft-layout-v2"
SHORT_CUDA = "short-mmq-v1"
FEEDBACK = "paired-layout-v1"
NATIVE = {"llama_backend_init": "libllama.so", "ggml_init": "libggml-base.so",
          "ggml_backend_reg_count": "libggml.so", "backend/CPU": "libggml-cpu.so",
          "backend/CUDA": "libggml-cuda.so"}
# 156 launches per four 149-token pairs on the pinned model. Mixed prompts
# can follow different branches and cannot make up a missed regular wave.
REGULAR_MINIMUM = tuple(39 * (width // 2) for width in (2, 4, 8, 16) for _ in range(2))


def short_bits(layout):
    if "short_bits" not in layout:
        return None
    if type(layout["short_bits"]) is not list:
        raise ValueError("invalid short layout descriptor")
    return tuple(layout["short_bits"])


def validate(layout):
    if (type(layout) is not dict or set(layout) - {"short_bits", "dual"} != {"bits", "sha256", "parent", "routing"}
            or ("dual" in layout and layout["dual"] is not True)
            or type(layout["bits"]) is not list
            or any(type(layout[k]) is not str or not DIGEST.fullmatch(layout[k]) for k in ("parent", "routing"))
            or layout_codegen.digest(tuple(layout["bits"]), short_bits=short_bits(layout),
                                     dual=layout.get("dual", False)) != layout["sha256"]):
        raise ValueError("unbound Q4_K layout")


def bind(plan, parent):
    if plan and "layout" in plan:
        validate(plan["layout"])
        if plan["layout"]["parent"] != parent:
            raise ValueError("layout does not follow the active decision")


def validate_routes(routes):
    if (type(routes) is not dict or set(routes) != {"train", "holdout"}
            or any(type(group) is not list or not 1 <= len(group) <= 256 for group in routes.values())
            or any(type(r) is not list or len(r) != 2 or type(r[1]) is not list or len(r[1]) != 405
                   for group in routes.values() for r in group)):
        raise ValueError("expected paired 405-column routing traces")


def _exclusions(champion, parent, history, dual):
    """Move to a new expression on a confirmed local per-load latency loss.

    Both orders must agree at the same load. A loss for a combination of
    settings guides exploration without attributing causality to the header.
    """
    runtime = (champion or {}).get("runtime", {})
    if "layout_feedback" not in runtime:
        return set(), set()
    if (runtime["layout_feedback"] != FEEDBACK or not ttft_feedback.enabled(champion)
            or type(history) is not list or not history or history[-1].get("active") != parent):
        raise ValueError("missing local layout feedback history")
    identity = sha(encode(champion))
    shorts = layout_codegen.SHORT_GRAMMAR if dual else (None,)
    expressions = {ttft_feedback.binding(parent, identity, PROTOCOL,
                                         layout_codegen.digest(bits, short_bits=short,
                                                               dual="dual_dispatch" in runtime)): (bits, short)
                   for bits in expert_layout.GRAMMAR for short in shorts}
    excluded, rejected = set(), set()
    if dual:
        screen = {"champion": identity, "protocol": PROTOCOL, "wave": {"lead": runtime["mixed_lead"]}}
        scope = ttft_feedback._panel_fit(screen, parent, history)["scope"]
    positions = range(0, ttft_feedback.SIZE, len(ttft_feedback.METRICS))
    for row in reversed(history):
        if row["status"] in ("passed", "revoked") or row["champion"] != parent or row["active"] != parent:
            break
        feedback = row.get("feedback")
        if row["status"] != "veto" or feedback is None:
            continue
        if feedback["context"] not in expressions:
            continue
        bits, short = expressions[feedback["context"]]
        if dual:
            extra = feedback["panels"]
            if extra["scope"] != scope:
                raise ValueError("wrong mixed routing feedback scope")
            # A consistent mixed median OR tail loss directs the next J8
            # proposal. This does not isolate a causal kernel effect.
            if (any(max(column) < 0 for column in zip(*extra["mixed"], strict=True))
                    or any(max(column) < 0 for column in zip(*extra.get("capacity", ()), strict=True))):
                rejected.add(short)
        ttft_feedback.errors(feedback)  # validates both complete comparison orders
        if any(all(order[i] < -math.log(1.01) for order in feedback["orders"]) for i in positions):
            excluded.add(bits)
    return excluded, rejected


def _excluded(champion, parent, history):
    return _exclusions(champion, parent, history, False)[0]


def _short_proxy(records):
    """Project long routes to a 62-token rectangle, never to a timing or a win.

    Scale repeated tiles by 62/149 (one tile retained per expert), preserving
    order, then pad to the J8 fixture's 256 + 62 columns. There are at most
    256 experts and 149 additional long columns on the pinned route format.
    """
    result = []
    for _, labels in records:
        cols = [e for e, run in itertools.groupby(labels) if e is not None
                for _ in range(1 + (len(list(run)) - 1) * 62 // 149)]
        if len(cols) > 318:
            raise ValueError("impossible short routing projection")
        result.append([8, cols + [None] * (318 - len(cols))])
    return result


class LayoutUnavailable(ValueError):
    """Valid labels but no eligible expression for an isolated device experiment."""


def select(routes, parent, *, champion=None, history=None):
    """Rank eligible expressions on training labels alone, then allow one held-out veto."""
    validate_routes(routes)
    runtime = (champion or {}).get("runtime", {})
    slabs = arrival_policy.dual_enabled(champion or {})
    dual = "mixed_cuda" in runtime
    if dual and (runtime["mixed_cuda"] != SHORT_CUDA or runtime.get("mixed_lead") not in (mixed_policy.DEEP, mixed_policy.SPLIT)
                 or runtime.get("mixed_policy") != mixed_policy.VERSION
                 or runtime.get("layout_feedback") != FEEDBACK or runtime.get("panel_feedback") != ttft_feedback.PANELS
                 or "burst_counterprobe" in runtime):
        raise ValueError("invalid mixed CUDA scope")
    excluded, rejected = _exclusions(champion, parent, history, dual)
    if len(excluded) == len(expert_layout.GRAMMAR):
        # Still check the labels and disjointness before reporting a clean stop.
        expert_layout.search(routes["train"], routes["holdout"])
        raise LayoutUnavailable("all local layout expressions rejected")
    result = expert_layout.search(routes["train"], routes["holdout"], excluded=excluded)
    if not result["emit"]:
        raise LayoutUnavailable("no Q4_K layout improved both routing partitions")
    bits = result["bits"]
    layout = {"bits": bits, "parent": parent, "routing": sha(encode(routes))}
    if dual:
        eligible = set(layout_codegen.SHORT_GRAMMAR) - rejected
        if not eligible:
            raise LayoutUnavailable("all local short expressions rejected")
        proposal = expert_layout.search(_short_proxy(routes["train"]), _short_proxy(routes["holdout"]),
                                        excluded=set(expert_layout.GRAMMAR) - eligible)
        if not proposal["emit"]:
            raise LayoutUnavailable("no short expression improved both routing partitions")
        layout["short_bits"] = proposal["bits"]
    if slabs:
        layout["dual"] = True
    layout["sha256"] = layout_codegen.digest(tuple(bits), short_bits=short_bits(layout), dual=layout.get("dual", False))
    validate(layout)
    return layout


def native(binary):
    if (type(binary) is not dict or not set(NATIVE.values()) <= binary.keys()
            or any(type(binary[k]) is not str or not DIGEST.fullmatch(binary[k]) for k in NATIVE.values())):
        raise ValueError("incomplete frozen layout probe identity")
    return {tag: binary[name] for tag, name in NATIVE.items()}


def short_execution(sample, plan):
    """Cover both sorted mixed repetitions and two independent delayed waves."""
    dual = "short_bits" in plan.get("layout", {})
    info, mixed = sample.get("execution", {}), sample.get("mixed", {})
    if any(type(section) is not dict or ("short_calls" in section) != dual for section in (info, mixed)):
        raise ValueError("unbound short MMQ evidence")
    if ("deferrals" in mixed) != ("cohort" in plan) or (
            "cohort" in plan and mixed.get("stagger", {}).get("split") != plan["cohort"]):
        raise ValueError("unbound cohort counters")
    if ("join_steps" in mixed) != ("join" in plan):
        raise ValueError("unbound first decode counters")
    odd = "odd_triple" in plan
    if ("odd_triples" in mixed) != odd or odd and (
            not dual or plan["layout"].get("dual") is not True or "stripe_map" not in plan
            or type(plan["odd_triple"]) is not int or plan["odd_triple"] != 1
            or plan.get("triple") != 0 or {"short", "lead", "bins", "cohort", "join"}.intersection(plan)
            or type(mixed.get("stagger")) is not dict or mixed["stagger"].get("split") != 7):
        raise ValueError("unbound odd triple counters")
    if not dual:
        return
    calls = info["short_calls"]
    # Sorted lengths give 10 pairs/singles at cap 2. At cap 3 or 4 the
    # 3x55 batch is out of range. The 4x31 batch remains eligible.
    # The odd-only rule removes a 2x55 pair and 1x55 single from J8.
    cap = "odd" if odd else plan.get("short", 2)
    batches = {2: 10, 3: 7, 4: 6, "odd": 8}[cap]
    if (type(calls) is not list or len(calls) != 10 or any(type(x) is not int for x in calls)
            or any(calls[:8]) or any(not 39 * batches <= x <= 40 * batches for x in calls[8:])):
        raise ValueError("incomplete or unexpected short MMQ dispatch")
    mixed_policy.check(sample, cap)
    # The staggered probe admits 2+14 and 10+6 in distinct calls. Reordering
    # by prompt length happens within each cohort. A lead changes the latter.
    delayed = (11, 11) if plan.get("lead") in (1, 2) else {2: (11, 12), 3: (9, 9), 4: (7, 9), "odd": (11, 10)}[cap]
    if any(not 39 * n <= x <= 40 * n for x, n in zip(mixed["short_calls"], delayed, strict=True)):
        raise ValueError("unexpected staggered short MMQ dispatch")


def execution(sample, plan, binary):
    """Require dispatch in every regular wave, independently of the two mixed waves."""
    info = sample.get("execution")
    short_execution(sample, plan)
    if ("bin_moves" in sample.get("mixed", {})) != (plan.get("bins") == 1):
        raise ValueError("unbound late sequence placement")
    keys = {"native", "header", "calls"}
    if "short_bits" in plan.get("layout", {}):
        keys.add("short_calls")
    if "stripe_map" in plan:
        keys.add("stripe_calls")
    if (type(info) is not dict or set(info) != keys
            or info["native"] != native(binary)):
        raise ValueError("unbound probe image")
    descriptor = plan.get("layout")
    calls = info["calls"]
    if descriptor is None:
        if info["header"] is not None or calls is not None:
            raise ValueError("unexpected remap in parent probe")
    elif (info["header"] != descriptor["sha256"] or type(calls) is not list
          or len(calls) != len(REGULAR_MINIMUM) + 2
          or any(type(x) is not int or x < 0 for x in calls) or sum(calls) >= 2**63
          or any(calls[i] < minimum for i, minimum in enumerate(REGULAR_MINIMUM))):
        raise ValueError("incomplete per-wave layout dispatch")
    if "stripe_map" in plan:
        rows = info["stripe_calls"]
        if type(rows) is not list or len(rows) != 10:
            raise ValueError("missing column dispatch evidence")
        selections = dict(zip(wave_policy.COLUMNS, plan["stripe_map"], strict=True))
        for row, width in zip(rows, (2, 2, 4, 4, 8, 8, 16, 16, 16, 16), strict=True):
            wave_policy.dispatch_delta([0] * 9, row, plan, width)
            if selections.get(width) and not row[width]:
                raise ValueError("inactive direct column dispatch")
