"""Regrade the J=8 MMQ host-dispatch markers in paired 35B service trials.

The counter includes graph capture submissions. It does not count CUDA graph
replays. A positive delta only proves that the target was submitted by the host.
"""
from __future__ import annotations

from ironmule._experience_store import DIGEST, encode

from . import paired_35b

VERSION = "j8-fixed-depth-v1"
HEADER = "d137d31931bd1447209cc2dcc87a62212d8e4e72525db2e5c63402e15762846f"
BUILD = "c51ca9f072050f994bd3164b90c65a95db1db2e6b9b25aa84bb54d9dcd6fbac6"
PRIOR = "a20b4443df3bb15817da7831a34ed0dd709141bf797596228a78dd9e58d5c57d"
REPEAT = "38f61415ebf083add432a86284d257cb9733496bd9d19332b6ef2e6c0e26de1d"
THIRD = "1287e0b219126094377ca840b8376f1d64d839d74fbf62f7a829bf9ff734da7f"
PANEL_FIELD = "profile_mmq_panel"
FIELD = "profile_mmq_calls"
DIGEST_FIELD = "profile_mmq_sha256"
LAYERS = 39


def assigned(scope):
    runtime = scope.get("runtime")
    if not isinstance(runtime, dict) or "profile_mmq" not in runtime:
        return False
    receipt = runtime["profile_mmq"]
    hardware = scope["hardware"]
    if (type(receipt) is not dict or set(receipt) != {"version", "header", "build", "panel", "device"}
            or receipt["version"] != VERSION or receipt["header"] != HEADER
            or receipt["build"] != BUILD or receipt["panel"] in (PRIOR, REPEAT, THIRD)
            or not all(type(receipt[k]) is str and DIGEST.fullmatch(receipt[k]) for k in ("panel", "device", "build"))
            or hardware.get("gpu") != "NVIDIA RTX A6000" or hardware.get("cc") != "8.6"
            or receipt["device"] != hardware.get("device_sha256") or "width8" in runtime):
        raise ValueError("invalid MMQ profile receipt")
    if "strategy" not in scope:
        return False
    plan = scope["strategy"]
    if (type(plan) is not dict or any(type(plan.get(k)) is not int or plan[k] for k in ("triple", "tile"))
            or "layout" in plan):
        raise ValueError("unbound MMQ profile strategy")
    return True


def _reading(state, panel):
    prefill = state.get("prefill") or {}
    fields = {k for k in prefill if k.startswith("profile_mmq")}
    if panel is None:
        if fields:
            raise ValueError("unexpected MMQ profile marker on control")
        return None
    if (fields != {FIELD, DIGEST_FIELD, PANEL_FIELD} or prefill[DIGEST_FIELD] != HEADER
            or prefill[PANEL_FIELD] != panel or "width8_calls" in prefill
            or not {"calls", "prompts", "rows"} <= prefill.keys()
            or "layout_calls" in prefill or "short_mmq_calls" in prefill
            or type(prefill[FIELD]) is not int or not 0 <= prefill[FIELD] < 2**63
            or state["argmax_on_device"] is not True or type(state["fallback"]) is not int or state["fallback"]
            or type(state["compact"]) is not int or not 0 <= state["compact"] < 2**63):
        raise ValueError("invalid MMQ profile snapshot")
    return prefill[FIELD]


def snapshot(state, scope, name, count):
    """The idle worker has no per-request prefill telemetry before its first reply."""
    active = assigned(scope) and name == "B"
    if count or state.get("prefill"):
        _reading(state, scope["runtime"]["profile_mmq"]["panel"] if active else None)


def _candidate(arm, seed, panel):
    from . import wave_watch

    result = arm["result"]
    if result["seed"] != seed:
        raise ValueError("MMQ profile candidate seed mismatch")
    paired_35b.replay(result)
    prev = arm["before"]
    calls = _reading(prev, panel)
    deltas = []
    for section in ("copy_waves", "quality_waves"):
        for wave in result[section]:
            now = wave["worker"]
            new = _reading(now, panel)
            delta = new - calls
            lengths = [r["prompt_tokens"] for r in wave["requests"]]
            size = len(lengths)
            if now["compact"] - prev["compact"] != sum(r["completion_tokens"] for r in wave["requests"]):
                raise ValueError("unmatched MMQ profile wave")
            if section == "copy_waves":
                if delta or set(lengths) != {149}:
                    raise ValueError("unexpected MMQ profile copy activation")
            else:
                if any(not 26 <= n <= 55 for n in lengths):
                    raise ValueError("unexpected MMQ profile prompt length")
                before, after = prev["prefill"], now["prefill"]
                pairs = wave_watch._delta(before, after, "calls", size//2)
                prompts = wave_watch._delta(before, after, "prompts", size)
                rows = wave_watch._delta(before, after, "rows", sum(lengths))
                if (prompts != 2*pairs or not wave_watch._group_shapes(lengths, pairs, 0, rows)
                        or not 0 <= delta <= LAYERS*(size - prompts + pairs) or delta % LAYERS):
                    raise ValueError("impossible MMQ profile launch count")
                deltas.append(delta)
            calls, prev = new, now
    if _reading(arm["after"], panel) != calls or encode(arm["after"]) != encode(prev):
        raise ValueError("MMQ profile final wave differs from end snapshot")
    return deltas


def verify(archive):
    """Return mixed host counts by order. A valid zero must veto qualification."""
    from .paired_watch import ORDERS

    try:
        scope = archive["scope"]
        active = assigned(scope)
        runtime = scope.get("runtime")
        marked = isinstance(runtime, dict) and "profile_mmq" in runtime
        parent = archive.get("champion")
        if active:
            if (not parent or "strategy" in parent or parent["hardware"] != scope["hardware"]
                    or parent["runtime"].get("profile_mmq") != runtime["profile_mmq"]):
                raise ValueError("missing MMQ profile G1 controls")
        elif marked and parent is not None:
            raise ValueError("missing MMQ profile candidate strategy")
        counts = []
        for period, seed, order in zip(archive["rounds"], paired_35b.SEEDS, ORDERS, strict=True):
            if active and (period["seed"] != seed or tuple(a["name"] for a in period["arms"]) != order):
                raise ValueError("invalid MMQ profile order")
            for arm in period["arms"]:
                if active and arm["name"] == "B":
                    counts.append(_candidate(arm, seed, runtime["profile_mmq"]["panel"]))
                else:
                    _reading(arm["before"], None)
                    _reading(arm["after"], None)
                    for section in ("copy_waves", "quality_waves"):
                        for wave in arm["result"][section]:
                            _reading(wave.get("worker", {}), None)
        return counts
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("incomplete MMQ profile evidence") from exc
