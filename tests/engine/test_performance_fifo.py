"""Clock rounding, group reconstruction, ring continuity and non-causal labels."""

from copy import deepcopy

import pytest
from test_performance_metrics import wave

from ironmule import performance_fifo as fifo


def group(n, limit=0, scan=None, done=None, live=0):
    return {
        "depth": n,
        "joined": int(limit > 0),
        "drained": 0,
        "streamed": live,
        "first_us": 900 if limit else None,
        "limit_ms": limit,
        "waited_us": 1200 if limit else 0,
        "scan_us": scan,
        "drain_us": done,
    }


def case(scan=2200, end=2200, *, live=0):
    seed = [group(1) for _ in range(16)]
    prev = {"version": "example", "groups": 16, "covered": 16, "events": seed}
    new = [group(1, 2, scan, end, live)]
    if not live:
        new.append(group(2))
    next_ = {
        "version": "example",
        "groups": 16 + len(new),
        "covered": 20,
        "events": (seed + new)[-16:],
    }
    w = wave(
        (100, 1000, 3, True),
        (1120, 2100, 3, True),
        (80, 999, 3, True),
        (1099, 2000, 3, True),
    )
    return prev, next_, w


def test_classifies_only_strictly_late_scans_and_visible_serialization():
    x = fifo.event(*case())
    assert x["window_split"] and x["gap_ms"] == 99
    for scan, end, expected in [
        (1900, 1999, "in_window"),
        (1900, 2000, "boundary"),
        (2000, 2100, "boundary"),
        (1999, 2001, "crossing"),
    ]:
        r = fifo.event(*case(scan, end))
        assert not r["window_split"] and r["phase"] == expected
    r = fifo.event(*case(live=2))
    assert not r["window_split"] and r["phase"] == "past_window" and r["gap_ms"] is None
    a, b, w = case()
    w["requests"][3]["ttft_ms"] = 960
    assert not fifo.event(a, b, w)["serial_signature"]


def test_never_attribute_a_stale_truncated_or_relabelled_ring_entry():
    before, after, w = case()
    for change in ("foreign", "stale", "missing", "clock", "label", "extra"):
        b = deepcopy(after)
        if change == "foreign":
            b["version"] = "other"
        if change == "stale":
            b["events"][0]["depth"] = 3
        if change == "missing":
            b["events"].pop()
        if change == "clock":
            b["events"][-2]["scan_us"] = 10
        if change == "label":
            b["events"][-2]["joined"] = True
        if change == "extra":
            b["events"][-2]["drained"] = 1
        with pytest.raises(ValueError):
            fifo.event(before, b, w)
