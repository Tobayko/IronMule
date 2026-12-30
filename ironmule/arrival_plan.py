"""Use a bounded local cost profile to predict cold, two-token waves.

The effective caller is Dream's offline mode. It is not a loader for
serving policy, an admission controller, or a benchmarking command.
"""

import json
import re

from . import arrival_forecast as model
from ._experience_store import encode, sha
from .trial_history import digest, integer, require

FORMAT = "cold-call-profile-v1"
SCENARIO = "ggml_cpu_prepared_ids_two_tokens"
MAX_SIZE = 128 * 1024


def export(training, hardware, engine):
    fitted = model.fit(training, hardware, engine)
    return (
        encode(
            {
                "format": FORMAT,
                "scenario": SCENARIO,
                "training": training,
                "hardware": hardware,
                "engine": engine,
                "fit": sha(encode(fitted)),
            }
        )
        + b"\n"
    )


def restore(data, expected):
    require(
        type(data) is bytes
        and 0 < len(data) <= MAX_SIZE
        and digest(expected)
        and sha(data) == expected
    )
    try:
        doc = json.loads(data)
        require(
            type(doc) is dict
            and set(doc)
            == {"format", "scenario", "training", "hardware", "engine", "fit"}
            and doc["format"] == FORMAT
            and doc["scenario"] == SCENARIO
            and encode(doc) + b"\n" == data
        )
    except (RecursionError, OverflowError, UnicodeError) as exc:
        raise ValueError("invalid cost profile") from exc
    fitted = model.fit(doc["training"], doc["hardware"], doc["engine"])
    require(digest(doc["fit"]) and sha(encode(fitted)) == doc["fit"])
    return fitted


def parse(spec, delay_ms):
    require(
        type(spec) is str
        and 0 < len(spec) <= 64
        and re.fullmatch(r"[1-9][0-9]{0,2}(?:[,+][1-9][0-9]{0,2})+", spec)
    )
    cohorts = [list(map(int, g.split(","))) for g in spec.split("+")]
    require(
        len(cohorts) in (1, 2)
        and all(2 <= len(x) <= 16 for x in cohorts)
        and (delay_ms is None if len(cohorts) == 1 else integer(delay_ms, 1, 199))
    )
    sizes = [value for group in cohorts for value in group]
    require(len(sizes) <= 16 and all(4 <= v <= 160 for v in sizes))
    return sizes, len(cohorts[0]), (delay_ms or 0) * 10**6


def layout(sizes, first):
    """Cold GGML pairs adjacent equal slots, rotating only cold singletons."""
    require(
        type(sizes) in (tuple, list)
        and integer(first, 2, len(sizes))
        and len(sizes) <= 16
        and len(sizes) - first != 1
        and all(integer(x, 4, 160) for x in sizes)
    )
    groups = [range(first)]
    if first < len(sizes):
        groups.append(range(first, len(sizes)))
    active = []
    for group in groups:
        order = sorted(group, key=sizes.__getitem__)
        active.append(order)
        odd = []
        i = 0
        while i < len(order):
            a = order[i]
            if i + 1 < len(order) and sizes[a] == sizes[order[i + 1]]:
                yield "prefill", [a, order[i + 1]], 2 * sizes[a]
                i += 2
            else:
                odd.append(a)
                i += 1
        if group.start == 0:
            odd = odd[1:] + odd[:1]
        for a in odd:
            yield "prefill", [a], sizes[a]
    for order in active:
        yield "decode", order, len(order)


def project(fitted, hardware, engine, sizes, first, lag_ns):
    """No clock is observed. A mismatched device must supply a new profile."""
    require(integer(lag_ns, 0, 199 * 10**6) and (lag_ns > 0) == (first < len(sizes)))
    timeline = []
    clients = [
        {"tokens": n, "available_ns": 0 if i < first else lag_ns}
        for i, n in enumerate(sizes)
    ]
    t = 0
    for kind, slots, rows in layout(sizes, first):
        cost = model.estimate(
            fitted, hardware, engine, kind == "prefill", rows, len(slots)
        )["selected"]
        timeline.append(
            {"stage": kind, "clients": slots, "rows": rows, "predicted_ns": cost}
        )
        for i in slots:
            c = clients[i]
            age = t - c["available_ns"]
            require(age >= 0)
            if kind == "prefill":
                c.update(
                    {
                        "ttft_ns": age + cost,
                        "before_ns": age,
                        "own_ns": cost,
                        "larger_term": "prior"
                        if age > cost
                        else ("own" if age < cost else "tie"),
                    }
                )
            else:
                c["end_ns"] = age + cost
        t += cost
    require(
        all(c["end_ns"] > c["ttft_ns"] > 0 for c in clients)
        and lag_ns < min(c["ttft_ns"] for c in clients[:first])
    )
    tail = max(c["ttft_ns"] for c in clients)
    active = max(c["ttft_ns"] for c in clients[:first])
    one = {}
    for term in ("before_ns", "own_ns"):
        one[term] = tail - max(c["ttft_ns"] - c[term] // 2 for c in clients)
    return {
        "scenario": SCENARIO,
        "estimated_only": True,
        "measurement": False,
        "activation_allowed": False,
        "launch_allowed": False,
        "hardware_transfer": False,
        "g2": False,
        "forecast_on": {
            "hardware": hardware,
            "engine": engine,
            "fit": sha(encode(fitted)),
        },
        "methods": {
            stage: fitted[stage]["selected"] for stage in ("prefill", "decode")
        },
        "requests": clients,
        "calls": timeline,
        "predicted_last_first_ns": tail,
        "predicted_end_ns": t,
        "predicted_extra_wait_to_next_poll_ns": active - lag_ns if lag_ns else 0,
        "fixed_order_sensitivity_if_halved_ns": one,
    }


def report(data, expected, spec, delay_ms):
    fitted = restore(data, expected)
    return project(fitted, fitted["hardware"], fitted["engine"], *parse(spec, delay_ms))
