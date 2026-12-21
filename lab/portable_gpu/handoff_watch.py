"""Reconstruct cold prefill regrouping from the paired worker and FIFO receipts."""
from __future__ import annotations

from collections import Counter

from ironmule import arrival_policy
from ironmule._experience_store import encode

from . import arrival_watch, paired_35b, wave_watch

VERSION = "cold-regroup-v1"
_PREFIX = "moe_handoff_"
_EVENTS = _PREFIX + "events"
_TOTALS = tuple(_PREFIX + key for key in ("checks", "initial", "early", "arrived", "joint"))
_FIELDS = {*_TOTALS, _EVENTS}


def _reading(state, assigned):
    prefill = state.get("prefill") or {}
    fields = {k for k in prefill if k.startswith(_PREFIX)}
    if not assigned:
        if fields:
            raise ValueError("unexpected handoff evidence on unassigned worker")
        return
    if (fields != _FIELDS or state["argmax_on_device"] is not True
            or type(state["fallback"]) is not int or state["fallback"]):
        raise ValueError("missing handoff evidence or invalid compact path")
    totals = [prefill[k] for k in _TOTALS]
    events = prefill[_EVENTS]
    # One long prompt for warmup, then only 18 eligible requests. The
    # bounded worker history cannot wrap during a paired HTTP arm.
    if (any(type(n) is not int or not 0 <= n < 2**63 for n in totals)
            or type(events) is not list or not len(events) == totals[0] <= 9):
        raise ValueError("invalid handoff counters")
    return totals, events


def _event(item):
    """Check cold slot order and count the exact contiguous native rectangles."""
    if (type(item) is not dict or set(item) != {"initial", "early", "arrived", "joint", "slots"}
            or any(type(item[k]) is not list or len(item[k]) > 16 or
                   any(type(n) is not int or not 26 <= n <= 55 for n in item[k])
                   for k in ("initial", "early", "arrived", "slots"))):
        raise ValueError("invalid handoff event")
    initial, early, arrived = item["initial"], item["early"], item["arrived"]
    joint = item["joint"]
    if (type(joint) is not int or not 2 <= len(initial) <= 15
            or not len(initial) + len(arrived) == joint <= 16
            or initial != sorted(initial) or arrived != sorted(arrived)):
        raise ValueError("incorrect handoff coverage")
    counts = Counter(initial)
    pair = next((n for n in initial if counts[n] >= 2), None)
    if (len(counts) < 2 or not any(count % 2 for count in counts.values())
            or pair is None and len(initial) != 2
            or early != ([pair, pair] if pair is not None else initial[:1])):
        raise ValueError("ineligible handoff prefix")
    tail = counts - Counter(early) + Counter(arrived)
    if item["slots"] != early + sorted(tail.elements()):
        raise ValueError("unexpected handoff slot order")
    pairs = [n for n, count in tail.items() for _ in range(count // 2)]
    if pair is not None:
        pairs.append(pair)
    return len(pairs), 2 * sum(pairs)


def _fits(item, row):
    """An atomic pre-reader packet cannot be split across native polls."""
    first = row["dispatch"]["consumers"]
    total = first + row["streamed"]
    packet = (row["early"] or {}).get("sent", 0)
    initial, joint = len(item["initial"]), item["joint"]
    if (not first <= initial <= joint <= total
            or any(first < n < first + packet for n in (initial, joint))):
        return False
    if first == row["depth"] and row["streamed"]:
        # Requests enqueued after a frame cannot have been served by
        # the admission that produced it. Clock ties are inconclusive.
        if initial > first and row["first_us"] > row["dispatch"]["frame_us"]:
            return False
        if joint > first and len(item["early"]) == 1 and row["first_us"] > row["dispatch"]["second_us"]:
            return False
    return True


def _capacity(events, commands):
    """Match distinct FIFO commands in order, bounding pairs outside each joint decode."""
    states = {0: 0}
    for row in commands:
        width = row["dispatch"]["consumers"] + row["streamed"]
        options = {index: pairs + width // 2 for index, pairs in states.items()}
        for index, pairs in states.items():
            if index < len(events) and _fits(events[index], row):
                extra = (width - events[index]["joint"]) // 2
                options[index + 1] = max(options.get(index + 1, -1), pairs + extra)
        states = options
    return states.get(len(events), -1)


def _mixed(previous, current, wave, events, scope):
    requests = wave["requests"]
    width = len(requests)
    if (any(r.get(key) for r in requests for key in ("hardware_probe", "cached_tokens", "cache_hit", "reused"))
            or any(not 26 <= r["prompt_tokens"] <= 55 for r in requests)):
        raise ValueError("handoff requires cold short prompts")
    if (wave_watch._delta(previous, current, "compact", 2**63) != sum(r["completion_tokens"] for r in requests)
            or wave_watch._delta(previous["requests"], current["requests"], "completed", width) != width
            or current["requests"]["failed"] or current["requests"]["cancelled"]):
        raise ValueError("unaccounted cold handoff results")
    a, b = previous["prefill"], current["prefill"]
    calls = wave_watch._delta(a, b, "calls", width // 2)
    rows = wave_watch._delta(a, b, "rows", width * 55)
    if wave_watch._delta(a, b, "prompts", width) != 2 * calls:
        raise ValueError("unexpected handoff pair count")
    plan = scope["strategy"]
    for state in (previous, current):
        arrival_watch.snapshot(state, scope, plan, state["requests"]["completed"])
    arrival_watch.wave(previous, current, plan, width, width - 2 * calls, elapsed_s=wave["elapsed_s"], scope=scope)
    count = current["arrivals"]["groups"] - previous["arrivals"]["groups"]
    commands = current["arrivals"]["events"][-count:]
    remaining = Counter(r["prompt_tokens"] for r in requests)
    live = Counter(r["prompt_tokens"] for r in requests if r["completion_tokens"] >= 2)
    for event in events:
        used, consumed = _event(event)
        calls -= used
        rows -= consumed
        remaining.subtract(event["slots"])
        live.subtract(event["slots"])
    if (any(n < 0 for n in live.values()) or not 0 <= calls <= _capacity(events, commands)
            or not wave_watch._feasible(tuple(remaining.elements()), calls, 0, rows)):
        raise ValueError("impossible handoff FIFO assignment or grouped prefill")
    return sum(bool(e["arrived"]) for e in events) if width == 16 else 0


def _candidate(arm, scope, seed):
    result = arm["result"]
    if result["seed"] != seed:
        raise ValueError("wrong handoff seed")
    paired_35b.replay(result)
    previous = arm["before"]
    totals, history = _reading(previous, True)
    if any(totals):
        raise ValueError("unexpected warmup handoff")
    active = 0
    for section in ("copy_waves", "quality_waves"):
        for wave in result[section]:
            current = wave["worker"]
            counts, trace = _reading(current, True)
            if encode(trace[:len(history)]) != encode(history):
                raise ValueError("handoff history rewritten")
            events = trace[len(history):]
            if section == "quality_waves":
                active += _mixed(previous, current, wave, events, scope)
            elif events:
                raise ValueError("handoff in long copy wave")
            expected = [len(events), *(sum(len(e[k]) for e in events) for k in ("initial", "early", "arrived")),
                        sum(e["joint"] for e in events)]
            if [x - y for x, y in zip(counts, totals, strict=True)] != expected:
                raise ValueError("handoff counters disagree with events")
            previous, totals, history = current, counts, trace
    if encode(_reading(arm["after"], True)) != encode((totals, history)):
        raise ValueError("handoff after final wave")
    return active


def verify(archive) -> list[int]:
    """Return fresh arrivals caught in the joint decode, counted by event per order."""
    from .paired_watch import ORDERS

    try:
        scope = archive["scope"]
        runtime = scope.get("runtime")
        marked = isinstance(runtime, dict) and "cold_handoff" in runtime
        if marked and runtime["cold_handoff"] != VERSION:
            raise ValueError("unknown handoff protocol")
        assigned = marked and arrival_policy.cold_handoff(scope, scope.get("strategy"))
        if assigned and not archive.get("champion"):
            raise ValueError("missing handoff incumbent")
        counts = []
        for i, period in enumerate(archive["rounds"]):
            if assigned and (i >= len(ORDERS) or period["seed"] != paired_35b.SEEDS[i]
                             or tuple(a["name"] for a in period["arms"]) != ORDERS[i]):
                raise ValueError("invalid handoff order")
            for arm in period["arms"]:
                if assigned and arm["name"] == "B":
                    counts.append(_candidate(arm, scope, paired_35b.SEEDS[i]))
                else:
                    _reading(arm["before"], False)
                    _reading(arm["after"], False)
                    for section in ("copy_waves", "quality_waves"):
                        for wave in arm["result"][section]:
                            _reading(wave["worker"] if assigned else wave.get("worker", {}), False)
        if assigned and len(counts) != len(ORDERS):
            raise ValueError("incomplete handoff orders")
        return counts
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("incomplete handoff evidence") from exc
