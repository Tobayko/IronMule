"""Reconstruct group replay scores from measured windows, independently of the planner."""
from __future__ import annotations

from . import live_watcher


_PEAKS = ("max_ttft_s", "max_e2e_s")
_ARMS = ("A", "B", "AA")


def window(result, trace_digest, requests, token_limit):
    """Keep enough evidence for another review after restart, without generated text or token IDs."""
    invalid = {"invalid": True}
    try:
        rows = result["rows"]
        if type(rows) is not list or len(rows) != requests or type(result["texts"]) is not list:
            return invalid
        if any(row["outcome"] != "ok" for row in rows):
            return {"failed": True}
        if any(type(r["tokens"]) is not int or not 1 <= r["tokens"] <= token_limit for r in rows):
            return invalid
        summary = live_watcher.measure(result, 1., 0.)
        summary["trace_sha256"] = trace_digest
        if not live_watcher._valid(summary, requests, 1., token_limit=token_limit):
            return invalid
        return {**summary, "max_ttft_s": max(r["ttft_s"] for r in rows),
                "max_e2e_s": max(r["e2e_s"] for r in rows)}
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
        return invalid


def _check_window(window, requests, token_limit):
    if type(window) is not dict:
        return False
    summary = {k: v for k, v in window.items() if k not in _PEAKS}
    return (live_watcher._valid(summary, requests, 1., token_limit=token_limit)
            and all(live_watcher._number(window.get(k)) for k in _PEAKS)
            and window["mean_ttft_s"] > 0
            and max(window["mean_ttft_s"], window["p95_ttft_s"]) <= window["max_ttft_s"]
            and max(window["max_ttft_s"], window["mean_e2e_s"], window["p95_e2e_s"])
            <= window["max_e2e_s"] <= window["span_s"])


def score(windows, order, previous, objective, *, min_requests, max_requests, token_limit, audit=False):
    """Require both controls and the scheduled order. An audit needs losses for its harm test."""
    if type(windows) is not dict or set(windows) != set(_ARMS) or order != live_watcher.order(len(previous)):
        raise ValueError("invalid group replay order")
    a, b, aa = (windows[k] for k in _ARMS)
    requests = a.get("requests") if type(a) is dict else None
    if (type(requests) is not int or not min_requests <= requests <= max_requests
            or not all(_check_window(w, requests, token_limit) for w in windows.values())):
        raise ValueError("incomplete group replay measurement")
    if (len({w["trace_sha256"] for w in windows.values()}) != 1
            or any(t["trace_sha256"] == a["trace_sha256"] for t in previous)):
        raise ValueError("unmatched or repeated group replay trace")
    if len({(w["outputs_sha256"], w["tokens"]) for w in windows.values()}) != 1:
        raise ValueError("replayed answers or token streams differed between arms")
    receipt = {"order": order, "windows": windows, "trace_sha256": a["trace_sha256"]}
    if objective == "latency":
        return {**receipt, **{k.lower(): w["cost"] for k, w in windows.items()}}
    if objective != "throughput":
        raise ValueError("unknown group replay objective")
    if not audit:
        for key in (*live_watcher.LOWER, *_PEAKS, *live_watcher.HIGHER):
            if key == "mean_itl_s" and all(w[key] is None for w in windows.values()):
                continue
            if any(w[key] is None for w in windows.values()):
                raise ValueError("inconsistent inter-token times")
            higher = key in live_watcher.HIGHER
            if ((higher and b[key] < max(a[key], aa[key]))
                    or (not higher and b[key] > min(a[key], aa[key]))):
                raise ValueError(f"group replay regression in {key}")
    return {**receipt, **{k.lower(): w["span_s"] / w["tokens"] for k, w in windows.items()},
            **{"f" + k.lower(): w["mean_ttft_s"] for k, w in windows.items()}}
