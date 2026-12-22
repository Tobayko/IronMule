"""Regrade the J=8 and J=16 MMQ host counters in paired 35B service trials.

The counters include graph capture submissions. They exclude CUDA graph
replays. A positive delta only proves that the target was submitted by the host.
"""
from __future__ import annotations

from typing import NamedTuple

from ironmule._experience_store import DIGEST, encode

from . import paired_35b

VERSION = "j8-j16-fixed-v1"
HEADER = "98d01cfee900d0e5ed0d1196c7dbbef865d7b6611a77eaf419373d574535f330"
BUILD = "c51ca9f072050f994bd3164b90c65a95db1db2e6b9b25aa84bb54d9dcd6fbac6"
PAIR_BUILD = "c1c9ad2f91791e1e9c1c5ba5abb945689f646fa20fa7ce83a62f72ecc6fddda4"
PRIOR = "a20b4443df3bb15817da7831a34ed0dd709141bf797596228a78dd9e58d5c57d"
REPEAT = "38f61415ebf083add432a86284d257cb9733496bd9d19332b6ef2e6c0e26de1d"
THIRD = "1287e0b219126094377ca840b8376f1d64d839d74fbf62f7a829bf9ff734da7f"
V24 = "a610e2419c98de2c80eee73542bea55795e8e629761f4bd3b0b97c69a99e5cc7"
V24_HEADER = "d137d31931bd1447209cc2dcc87a62212d8e4e72525db2e5c63402e15762846f"
STALE = (PRIOR, REPEAT, THIRD, V24)
PANEL_FIELD = "profile_mmq_panel"
FIELD = "profile_mmq_calls"
DIGEST_FIELD = "profile_mmq_sha256"
PAIR_FIELD = "profile_pair_calls"
PAIR_PANEL = "profile_pair_panel"
REGROUP_FIELD = "profile_pair_regroups"
LAYERS = 39


class Activation(NamedTuple):
    mixed: list[list[int]]
    paired: list[list[int]]
    inactive_pair: bool


def assigned(scope):
    runtime = scope.get("runtime")
    if not isinstance(runtime, dict) or {"profile_mmq", "profile_pair"}.isdisjoint(runtime):
        return False
    receipt = runtime.get("profile_mmq")
    hardware = scope["hardware"]
    if (type(receipt) is not dict or set(receipt) != {"version", "header", "build", "panel", "device"}
            or receipt["build"] != BUILD
            or not all(type(receipt[k]) is str and DIGEST.fullmatch(receipt[k]) for k in ("panel", "device"))
            or hardware.get("gpu") != "NVIDIA RTX A6000" or hardware.get("cc") != "8.6"
            or receipt["device"] != hardware.get("device_sha256") or "width8" in runtime):
        raise ValueError("invalid MMQ profile receipt")
    if receipt["version"] == "j8-fixed-depth-v1":
        # Read the one archived J=8 experiment without assigning any J=16 credit.
        if receipt["header"] != V24_HEADER or receipt["panel"] != V24 or "profile_pair" in runtime:
            raise ValueError("invalid historical MMQ profile receipt")
    else:
        pair = runtime.get("profile_pair")
        if (receipt["version"] != VERSION or receipt["header"] != HEADER or receipt["panel"] in STALE
                or type(pair) is not dict or set(pair) != {"build", "panel"} or pair["build"] != PAIR_BUILD
                or type(pair["panel"]) is not str or not DIGEST.fullmatch(pair["panel"])
                or pair["panel"] in STALE or pair["panel"] == receipt["panel"]):
            raise ValueError("invalid dual MMQ profile receipts")
    if "strategy" not in scope:
        return False
    plan = scope["strategy"]
    if (type(plan) is not dict or any(type(plan.get(k)) is not int or plan[k] for k in ("triple", "tile"))
            or "layout" in plan):
        raise ValueError("unbound MMQ profile strategy")
    return True


def _regroup_enabled(scope):
    plan = scope["strategy"]
    return "profile_pair" in scope["runtime"] and all(
        type(plan.get(k)) is int and plan[k] == value for k, value in (("burst", 1), ("ordered", 0), ("gather", 0))
    )


def _reading(state, runtime, *, regroup=False):
    prefill = state.get("prefill") or {}
    fields = {k for k in prefill if k.startswith(("profile_mmq", "profile_pair"))}
    if runtime is None:
        if fields:
            raise ValueError("unexpected MMQ profile marker on control")
        return None
    receipt = runtime["profile_mmq"]
    expected = {FIELD, DIGEST_FIELD, PANEL_FIELD}
    if "profile_pair" in runtime:
        expected.update((PAIR_FIELD, PAIR_PANEL))
        if prefill.get(PAIR_PANEL) != runtime["profile_pair"]["panel"]:
            raise ValueError("invalid MMQ profile pair snapshot")
    if regroup:
        expected.add(REGROUP_FIELD)
    pair = prefill.get(PAIR_FIELD, 0)
    deferrals = prefill.get(REGROUP_FIELD, 0)
    if (fields != expected or prefill[DIGEST_FIELD] != receipt["header"]
            or prefill[PANEL_FIELD] != receipt["panel"] or "width8_calls" in prefill
            or not {"calls", "prompts", "rows"} <= prefill.keys()
            or "layout_calls" in prefill or "short_mmq_calls" in prefill
            or type(prefill[FIELD]) is not int or not 0 <= prefill[FIELD] < 2**63
            or type(pair) is not int or not 0 <= pair < 2**63
            or type(deferrals) is not int or not 0 <= deferrals < 2**63
            or state["argmax_on_device"] is not True or type(state["fallback"]) is not int or state["fallback"]
            or type(state["compact"]) is not int or not 0 <= state["compact"] < 2**63):
        raise ValueError("invalid MMQ profile snapshot")
    return prefill[FIELD], pair, deferrals


def snapshot(state, scope, name, count):
    """The idle worker has no per-request prefill telemetry before its first reply."""
    active = assigned(scope) and name == "B"
    if count or state.get("prefill"):
        counters = _reading(state, scope["runtime"] if active else None, regroup=active and _regroup_enabled(scope))
        if counters and count <= 2 and counters[2]:
            raise ValueError("unexpected regroup during startup")


def _check_regroup(previous, current, scope, wave, lengths, pairs, rows, deferred):
    """Reconstruct eligible 6–8 request prefixes in distinct FIFO groups."""
    from . import arrival_watch, wave_watch

    if not 0 <= deferred <= min(len(lengths) // 6, pairs):
        raise ValueError("impossible mixed FIFO regroup count")
    if not deferred:
        return
    plan = scope["strategy"]
    for state in (previous, current):
        arrival_watch.snapshot(state, scope, plan, state["requests"]["completed"])
    arrival_watch.wave(previous, current, plan, len(lengths), len(lengths) - 2*pairs,
                       elapsed_s=wave["elapsed_s"], scope=scope)
    groups = current["arrivals"]["groups"] - previous["arrivals"]["groups"]
    events = current["arrivals"]["events"][-groups:]
    if not wave_watch._cohort_feasible(events, 7, lengths, deferred, pairs, rows):
        raise ValueError("impossible mixed FIFO regroup admission")


def _candidate(arm, seed, scope):
    from . import wave_watch

    result = arm["result"]
    if result["seed"] != seed:
        raise ValueError("MMQ profile candidate seed mismatch")
    paired_35b.replay(result)
    prev = arm["before"]
    runtime = scope["runtime"]
    regroup = _regroup_enabled(scope)
    calls, copies, deferred = _reading(prev, runtime, regroup=regroup)
    if deferred:
        raise ValueError("unexpected regroup during warmup")
    mixed, paired, regroups = [], [], []
    missing = False
    for section in ("copy_waves", "quality_waves"):
        for wave in result[section]:
            now = wave["worker"]
            new, copy, total = _reading(now, runtime, regroup=regroup)
            delta, copy_delta = new - calls, copy - copies
            lengths = [r["prompt_tokens"] for r in wave["requests"]]
            size = len(lengths)
            if now["compact"] - prev["compact"] != sum(r["completion_tokens"] for r in wave["requests"]):
                raise ValueError("unmatched MMQ profile wave")
            before, after = prev["prefill"], now["prefill"]
            pairs = wave_watch._delta(before, after, "calls", size//2)
            prompts = wave_watch._delta(before, after, "prompts", size)
            rows = wave_watch._delta(before, after, "rows", sum(lengths))
            if prompts != 2*pairs or not wave_watch._group_shapes(lengths, pairs, 0, rows):
                raise ValueError("impossible MMQ profile group")
            if section == "copy_waves":
                if delta or total or set(lengths) != {149}:
                    raise ValueError("unexpected MMQ profile copy activation")
                if "profile_pair" in runtime:
                    if not 0 <= copy_delta <= LAYERS*pairs or copy_delta % LAYERS:
                        raise ValueError("impossible MMQ profile pair count")
                    missing |= pairs > 0 and copy_delta == 0
                    paired.append(copy_delta)
            else:
                if copy_delta or any(not 26 <= n <= 55 for n in lengths):
                    raise ValueError("unexpected MMQ profile mixed wave")
                if not 0 <= delta <= LAYERS*(size - prompts + pairs) or delta % LAYERS:
                    raise ValueError("impossible MMQ profile launch count")
                if regroup:
                    _check_regroup(prev, now, scope, wave, lengths, pairs, rows, total - deferred)
                    regroups.append(total - deferred)
                mixed.append(delta)
            calls, copies, deferred, prev = new, copy, total, now
    final = _reading(arm["after"], runtime, regroup=regroup)
    if final != (calls, copies, deferred) or encode(arm["after"]) != encode(prev):
        raise ValueError("MMQ profile final wave differs from end snapshot")
    return mixed, paired, regroups, missing or ("profile_pair" in runtime and not any(paired))


def _inspect(archive):
    from .paired_watch import ORDERS

    try:
        scope = archive["scope"]
        active = assigned(scope)
        runtime = scope.get("runtime")
        marked = isinstance(runtime, dict) and "profile_mmq" in runtime
        parent = archive.get("champion")
        if active:
            if (not parent or "strategy" in parent or parent["hardware"] != scope["hardware"]
                    or parent["runtime"].get("profile_mmq") != runtime["profile_mmq"]
                    or parent["runtime"].get("profile_pair") != runtime.get("profile_pair")
                    or "profile_pair" in parent["runtime"] and "profile_pair" not in runtime):
                raise ValueError("missing MMQ profile G1 controls")
        elif marked and parent is not None:
            raise ValueError("missing MMQ profile candidate strategy")
        counts, paired, regroups = [], [], []
        inactive = False
        for period, seed, order in zip(archive["rounds"], paired_35b.SEEDS, ORDERS, strict=True):
            if active and (period["seed"] != seed or tuple(a["name"] for a in period["arms"]) != order):
                raise ValueError("invalid MMQ profile order")
            for arm in period["arms"]:
                if active and arm["name"] == "B":
                    mixed, copies, deferred, missing = _candidate(arm, seed, scope)
                    counts.append(mixed)
                    if copies:
                        paired.append(copies)
                    if deferred:
                        regroups.append(deferred)
                    inactive |= missing
                else:
                    _reading(arm["before"], None)
                    _reading(arm["after"], None)
                    for section in ("copy_waves", "quality_waves"):
                        for wave in arm["result"][section]:
                            _reading(wave.get("worker", {}), None)
        return Activation(counts, paired, inactive), regroups
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("incomplete MMQ profile evidence") from exc


def inspect(archive):
    """Separate malformed traces from valid inactivity, which vetoes qualification."""
    return _inspect(archive)[0]


def verify(archive):
    """Return J=8 submissions for each mixed wave in both trial orders."""
    return inspect(archive).mixed


def pair_deltas(archive):
    """Return J=16 host submissions for all fourteen copy waves per order."""
    return inspect(archive).paired


def regroup_deltas(archive):
    """Return both mixed-wave deferral counts per order, or [] when unassigned."""
    return _inspect(archive)[1]
