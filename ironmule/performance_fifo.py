"""Find client-visible serialization after a bounded FIFO join.

Consumes already verified arrival records. Enqueue ages and client SSE times
have different epochs. Compare counts and order statistics, never subtract
one clock domain from the other. The scheduler release check stays external.
"""

from __future__ import annotations

from collections import Counter

from ._experience_store import encode, sha
from .performance_metrics import measure
from .resource_roofline import _nat


def _check(rule):
    if not rule:
        raise ValueError("unreplayable FIFO observation")


def _phase(event, width):
    depth, paid, direct, live = (
        event.get(k, 0) for k in ("depth", "joined", "drained", "streamed")
    )
    _check(
        _nat(depth, 1, width)
        and _nat(paid, 0, 1)
        and _nat(direct)
        and _nat(live)
        and depth + paid + direct + live <= width
    )
    wait, ms = event["waited_us"], event["limit_ms"]
    _check(_nat(wait) and _nat(ms) and (not paid or 0 < wait <= ms * 1000))
    start, end = event.get("scan_us"), event.get("drain_us")
    _check(
        (start is end is None and not direct)
        or (_nat(start, wait) and _nat(end, start))
    )
    _check(not (paid and direct and end > ms * 1000))
    suffix = width - depth - paid
    if not paid or not suffix or start is None:
        return "not_exposed"
    # scan_us and drain_us are rounded upwards by queue_arrivals. Equality
    # cannot distinguish one nanosecond before the deadline from the boundary.
    if start > 1000 * ms:
        return "past_window"
    if start == 1000 * ms or end == 1000 * ms:
        return "boundary"
    if end > 1000 * ms:
        return "crossing"
    return "in_window"


def event(before, after, wave):
    _check(
        type(before) is dict
        and type(after) is dict
        and before.get("version") == after.get("version")
    )
    width = wave["width"]
    n = after["groups"] - before["groups"]
    _check(
        _nat(before["groups"])
        and _nat(after["groups"])
        and _nat(width, 1, 16)
        and 1 <= n <= width
    )
    history = after["events"]
    _check(
        len(before["events"]) == min(16, before["groups"])
        and len(history) == min(16, after["groups"])
        and after["covered"] - before["covered"] == width
    )
    tail = history[-n:]
    _check(encode(history) == encode((before["events"] + tail)[-16:]))
    checks = [_phase(e, width) for e in tail]
    sizes = [
        e["depth"] + e["joined"] + e["streamed"] + e.get("drained", 0) for e in tail
    ]
    _check(sum(sizes) == width)
    requests = measure([wave])
    prefix = sizes[0]
    group = tail[0]
    firsts = sorted(row["ttft_ms"] for row in wave["requests"])
    finishes = sorted(row["latency_ms"] for row in wave["requests"])
    gap = firsts[prefix] - finishes[prefix - 1] if n > 1 else None
    sequence = gap is not None and gap >= 0
    return {
        "phase": checks[0],
        "groups": n,
        "prefix": prefix,
        "width": width,
        "clock": [
            group.get(k)
            for k in (
                "depth",
                "limit_ms",
                "first_us",
                "waited_us",
                "scan_us",
                "drain_us",
                "drained",
                "streamed",
            )
        ],
        "ttft_max_ms": requests["ttft_max_ms"],
        "elapsed_ms": 1000 * requests["elapsed_s"],
        "gap_ms": gap,
        "serial_signature": sequence,
        "window_split": sequence and checks[0] == "past_window",
        "source": sha(encode([tail, firsts, finishes])),
    }


def analyze(archive):
    """Report episodes even when their elapsed time improved. No case thresholds."""
    out = []
    unknown = 0
    counts = Counter()
    for period in archive["rounds"]:
        arms = {a["name"]: a for a in period["arms"]}
        _check(len(period["arms"]) == len(arms) == 3 and set(arms) == {"A", "B", "AA"})
        b = arms["B"]
        previous = b["before"].get("arrivals")
        for section in ("copy_waves", "quality_waves"):
            controls = [arms[k]["result"][section] for k in ("A", "AA")]
            for index, (wave, left, right) in enumerate(
                zip(b["result"][section], *controls, strict=True)
            ):
                target = wave.get("worker", {}).get("arrivals")
                if previous is None and target is None:
                    unknown += 1
                    continue
                _check(
                    previous is not None
                    and target is not None
                    and wave["width"] == left["width"] == right["width"]
                )
                row = event(previous, target, wave)
                previous = target
                counts[row["phase"]] += 1
                if row["phase"] == "not_exposed" and not row["serial_signature"]:
                    continue
                comparison = [
                    max(q["ttft_ms"] for q in group["requests"])
                    for group in (left, right)
                ]
                out.append(
                    {
                        **row,
                        "seed": period["seed"],
                        "section": section,
                        "index": index,
                        "controls_max_ms": comparison,
                        "slower_than_both": row["ttft_max_ms"] > max(comparison),
                    }
                )
    return {
        "counts": dict(counts),
        "unobserved": unknown,
        "episodes": out,
        "past_window_serial": sum(x["window_split"] for x in out),
        "hypothesis": "compare_post_send_suffix_poll"
        if any(x["window_split"] for x in out)
        else None,
        "cause": None,
        "permission": False,
    }
