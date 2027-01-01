"""Independent checks over measured scheduling windows. No access to the learner."""
from __future__ import annotations

import math
import statistics

from friday_evidence.canonical import canonical_sha256

LOWER = ("mean_ttft_s", "p50_ttft_s", "p95_ttft_s", "mean_e2e_s", "p50_e2e_s", "p95_e2e_s", "mean_itl_s")
HIGHER = ("tok_s", "requests_s")
RULE = {"gain_bp": 100, "extra_gain_bp": 25, "extra_pairs": 2, "canary_every": 4, "canary_groups": 4,
        "lower": list(LOWER), "higher": list(HIGHER)}


def requirements(base_pairs, promotions):
    return {"pairs": base_pairs + RULE["extra_pairs"] * promotions,
            "gain_bp": RULE["gain_bp"] + RULE["extra_gain_bp"] * promotions}


def order(index):
    return ["B", "A", "AA"] if index % 2 else ["A", "B", "AA"]


def _number(value):
    return type(value) in (float, int) and 0 <= value < 1e15


def _digest(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def stream_digest(ids, prompt_tokens, completion_tokens, finish):
    """Include tokens which produced no visible text. Missing frames cannot prove equality."""
    if (type(ids) is not list or type(completion_tokens) is not int or len(ids) != completion_tokens
            or not ids or any(type(token) is not int or not 0 <= token < 2**64 for token in ids)
            or type(prompt_tokens) is not int or prompt_tokens < 1 or finish not in ("stop", "length")):
        return None
    return canonical_sha256([ids, prompt_tokens, completion_tokens, finish])


def output_digest(rows, texts):
    """One ordered digest for an entire replay window, including per-request token counts."""
    if (not rows or len(texts) != len(rows) or not all(type(text) is str and text for text in texts)
            or any(not _digest(r.get("token_stream_sha256")) or type(r.get("tokens")) is not int
                   or r["tokens"] < 1 for r in rows)):
        return None
    return canonical_sha256([[text, r["tokens"], r["token_stream_sha256"]] for text, r in zip(texts, rows)])


def dispatch_digest(groups, requests):
    """Hash actual grouping, order and applied gather rules, without IDs or timer noise."""
    if type(groups) is not list or not 1 <= len(groups) <= requests:
        return None
    seen = set()
    for group in groups:
        if type(group) is not list or len(group) != 2:
            return None
        gather, indices = group
        if (type(gather) is not int or not 0 <= gather <= 2000
                or type(indices) is not list or not 1 <= len(indices) <= 32):
            return None
        for index in indices:
            if type(index) is not int or not 0 <= index < requests or index in seen:
                return None
            seen.add(index)
    return canonical_sha256(groups) if len(seen) == requests else None


def measure(result, weight, penalty):
    """Summarize a synthetic replay without retaining any answer or request text."""
    rows, texts, span = result["rows"], result["texts"], result["span_s"]
    ttfts = sorted(r["ttft_s"] for r in rows if r["ttft_s"] is not None)
    ends = sorted(r["e2e_s"] for r in rows)
    itls = [r["itl_s"] for r in rows if r["itl_s"] is not None]
    failed = sum(r["outcome"] != "ok" for r in rows)
    n = len(rows)
    tokens = [r["tokens"] for r in rows]
    # Preserve comparison reports for failed replays, but make incomplete
    # timing or output evidence ineligible for qualification.
    complete = all(_number(r["ttft_s"]) and _number(r["e2e_s"]) and r["ttft_s"] <= r["e2e_s"] <= span
                   and (r["tokens"] == 1 or _number(r["itl_s"])) for r in rows)
    costs = [r["e2e_s"] + weight * (r["ttft_s"] or 0.) + (penalty if r["outcome"] != "ok" else 0.)
             for r in rows]
    out = {"cost": sum(costs) / max(n, 1), "requests": n, "failed": failed, "tokens": sum(tokens),
           "span_s": span, "mean_itl_s": statistics.fmean(itls) if itls else None,
           "tok_s": sum(tokens) / max(span, 1e-9), "requests_s": n / max(span, 1e-9),
           "outputs_sha256": output_digest(rows, texts) if complete else None,
           "dispatch_sha256": dispatch_digest(result.get("dispatch"), n)}
    for key, values in (("ttft_s", ttfts), ("e2e_s", ends)):
        out["mean_" + key] = statistics.fmean(values) if values else None
        out["p50_" + key] = statistics.median(values) if values else None
        out["p95_" + key] = values[math.ceil(.95 * len(values)) - 1] if values else None
    return out


def _valid(row, requests, weight, *, token_limit=128):
    if (type(row) is not dict or set(row) != {"trace_sha256", "outputs_sha256", "dispatch_sha256", "requests", "failed",
                                               "tokens", "span_s", "cost", *LOWER, *HIGHER}
            or not all(_digest(row[key]) for key in ("trace_sha256", "outputs_sha256", "dispatch_sha256"))
            or type(row["requests"]) is not int or row["requests"] != requests
            or type(row["failed"]) is not int or row["failed"] != 0
            or type(row["tokens"]) is not int or not requests <= row["tokens"] <= requests * token_limit):
        return False
    fields = (*LOWER, *HIGHER, "cost", "span_s")
    if row["tokens"] == requests and row["mean_itl_s"] is None:
        fields = tuple(k for k in fields if k != "mean_itl_s")
    return (all(_number(row[k]) for k in fields) and row["cost"] > 0 and row["span_s"] > 0
            and row["p50_ttft_s"] <= row["p95_ttft_s"] <= row["p95_e2e_s"] <= row["span_s"]
            and row["p50_ttft_s"] <= row["p50_e2e_s"] <= row["p95_e2e_s"]
            and row["mean_ttft_s"] <= row["mean_e2e_s"] <= row["span_s"]
            and math.isclose(row["cost"], row["mean_e2e_s"] + weight * row["mean_ttft_s"])
            and math.isclose(row["tok_s"] * row["span_s"], row["tokens"])
            and math.isclose(row["requests_s"] * row["span_s"], requests))


def check(windows, sequence, previous, *, requests, weight, gain_bp):
    """Each matched triplet must beat the stronger of both baselines independently."""
    if type(windows) is not dict or set(windows) != {"A", "B", "AA"} or sequence != order(len(previous)):
        raise ValueError("invalid replay order")
    a, b, aa = (windows[k] for k in ("A", "B", "AA"))
    if not all(_valid(w, requests, weight) for w in windows.values()):
        raise ValueError("invalid measurement")
    if (len({w["trace_sha256"] for w in windows.values()}) != 1
            or any(t["trace_sha256"] == a["trace_sha256"] for t in previous)):
        raise ValueError("unmatched or repeated trace")
    if len({(w["outputs_sha256"], w["tokens"]) for w in windows.values()}) != 1:
        raise ValueError("correctness")
    if b["dispatch_sha256"] in (a["dispatch_sha256"], aa["dispatch_sha256"]):
        raise ValueError("no demonstrated change in dispatch")
    improved = []
    for key in (*LOWER, *HIGHER):
        if key == "mean_itl_s" and all(w[key] is None for w in windows.values()):
            continue
        if any(w[key] is None for w in windows.values()):
            raise ValueError("invalid measurement")
        lower = key in LOWER
        best = (min if lower else max)(a[key], aa[key])
        delta = best - b[key] if lower else b[key] - best
        if delta < 0:
            raise ValueError(f"regression in {key}")
        if best > 0 and delta * 10000 > best * gain_bp:
            improved.append(key)
    if not improved:
        raise ValueError("no qualified gain")
    return {"a": a["cost"], "b": b["cost"], "aa": aa["cost"], "correct": True, "order": sequence,
            "trace_sha256": a["trace_sha256"], "improved": improved, "windows": windows}
