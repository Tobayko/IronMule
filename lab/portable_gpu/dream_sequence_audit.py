"""Reconstruct every expert action and match both logical streams to both references."""

import re
from itertools import product

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_sequence_collect as study
from .dream_match import need

panel = study.panel
trace = study.worker.trace
PAIRS = tuple(product(range(2), repeat=2))


def digest(x):
    return type(x) is str and re.fullmatch("[a-f0-9]{64}", x) is not None


def layer_ids(layer, n):
    need(
        set(layer) == {"ids", "stage", "tiled", "split"}
        and set(layer["stage"]) == set(trace.old.CHECKS)
        and all(digest(x) for x in layer["stage"].values())
        and digest(layer["tiled"])
        and digest(layer["split"]),
        "incomplete layer",
    )
    raw = bytes.fromhex(layer["ids"])
    need(len(raw) == 8 * n and raw.hex() == layer["ids"], "row count")
    ids = np.frombuffer(raw, dtype="u1").reshape(n, 8)
    need(
        np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
        and sha(ids.astype("<i4").tobytes()) == layer["stage"]["topk"],
        "altered routing",
    )
    return ids


def stamps(s):
    return (s["prefill"], s["decode"])


def ends(s):
    return (s["prefill"][-1], *s["decode"])


def view(s):
    return (
        stamps(s),
        [(t["edge"], [l["stage"] for l in t["layers"]]) for t in s["trace"]],
    )


def verify_pair(key, row, probe):
    mode, _, _, arm, rep = key
    need(
        encode(row["key"]) == encode(key)
        and set(row) == {"key", "streams"}
        and len(row["streams"]) == 2,
        "unplanned pair",
    )
    group_calls = panel.schedule(mode, arm, rep == 1)
    pair = row["streams"]
    for s, stream in enumerate(pair):
        count = sum(any(k == s for k, *_ in group) for group in group_calls)
        need(
            set(stream)
            == ({"prefill", "decode", "trace"} if probe else {"prefill", "decode"})
            and len(stream["prefill"]) == count
            and len(stream["decode"]) == 2
            and all(
                len(a) == 2 and all(digest(d) for d in a)
                for a in stream["prefill"] + stream["decode"]
            )
            and (not probe or len(stream["trace"]) == count),
            "wrong observation width",
        )
    if not probe:
        return
    for group in group_calls:
        length = group[0][3]
        taps = [pair[i]["trace"][int(start > 0)] for i, _, start, _ in group]
        for tap in taps:
            need(
                set(tap) == {"edge", "layers"}
                and len(tap["layers"]) == 3
                and set(tap["edge"]) == set(trace.old.BOUNDARY + trace.old.CACHE)
                and all(digest(x) for x in tap["edge"].values()),
                "cache or boundary",
            )
        for b in range(3):
            layers = [t["layers"][b] for t in taps]
            ids = np.vstack([layer_ids(q, length) for q in layers])
            rule = panel.ARMS.index(arm) if len(group) == 2 else 0
            counts, split = trace.dispatch(ids, length, len(group), rule)
            for i, layer in enumerate(layers):
                need(
                    layer["split"] == trace.bits(split)
                    and layer["tiled"] == trace.bits(counts[i] > 0),
                    "wrong expert action",
                )


def reconcile(reader, stock):
    pairs = {}
    for probe, rows in ((True, reader), (False, stock)):
        keys = list(panel.jobs(probe))
        need(len(rows) == len(keys), "incomplete study")
        for key, row in zip(keys, rows, strict=True):
            verify_pair(key, row, probe)
            if probe:
                pairs[key] = row["streams"]
                if key[-1] == 2:
                    need(
                        row["streams"] == pairs[(*key[:-1], 0)], "inconsistent reverse"
                    )
            else:
                need(
                    list(map(stamps, row["streams"])) == list(map(stamps, pairs[key])),
                    "instrumentation drift",
                )
    return pairs


def forecast(s, base):
    a, b = (r["trace"][0]["layers"][0] for r in (s, base))
    ok = all(a["stage"][x] == b["stage"][x] for x in trace.old.CHECKS[:-2])
    expected = a["tiled"] != b["tiled"]
    observed = a["stage"]["down"] != b["stage"]["down"]
    return {
        "comparable": ok,
        "prediction": expected,
        "changed": observed,
        "passed": ok and expected == observed,
    }


def earliest(s, base):
    for call, (a, b) in enumerate(zip(s["trace"], base["trace"], strict=True)):
        for i, (l, r) in enumerate(zip(a["layers"], b["layers"], strict=True)):
            for k in trace.old.CHECKS:
                if l["stage"][k] != r["stage"][k]:
                    return [call, i, k]
            edge = trace.old.BOUNDARY[i]
            if a["edge"][edge] != b["edge"][edge]:
                return [call, i, edge]
        for k in trace.old.BOUNDARY[3:] + trace.old.CACHE:
            if a["edge"][k] != b["edge"][k]:
                return [call, 3, k]
        if s["prefill"][call] != base["prefill"][call]:
            return [call, 3, "prefill"]
    for i, (a, b) in enumerate(zip(s["decode"], base["decode"], strict=True)):
        if a != b:
            return [i, 3, "decode"]
    return None


def contrasts(pair, other):
    matches = []
    for a, b in zip(pair, other, strict=True):
        matches.append(
            {
                "endpoints": ends(a) == ends(b),
                "argmax": all(
                    x[1] == y[1] for x, y in zip(ends(a), ends(b), strict=True)
                ),
                "prefill": a["prefill"][-1] == b["prefill"][-1],
                "decode": a["decode"] == b["decode"],
            }
        )
    return matches


def one(pairs, key):
    mode, i, j, arm, rep = key
    other = panel.SERIAL if mode == "copy" else panel.CHUNK
    ref = pairs[mode, i, j, other, rep]
    pair = pairs[key]
    companions = (
        pairs[mode, i, 1 - j, arm, rep][0],
        pairs[mode, 1 - i, j, arm, rep][1],
    )
    first = (
        [earliest(s, b) for s, b in zip(pair, ref, strict=True)]
        if arm != panel.SERIAL or mode == "copy"
        else None
    )
    separate = [int(x["split"], 16).bit_count() for x in pair[0]["trace"][0]["layers"]]
    result = {
        "key": list(key),
        "splits": separate,
        "slot_exact": pair == pairs[mode, i, j, arm, 1 - rep],
        "peer_exact": [
            view(a) == view(b) for a, b in zip(pair, companions, strict=True)
        ],
        "exact_segment": list(map(view, pair)) == list(map(view, ref)),
        "first_segment_divergence": first,
        "forecast": [forecast(s, b) for s, b in zip(pair, ref, strict=True)]
        if arm in panel.ARMS
        else [],
        "refs": {
            k: contrasts(pair, pairs[mode, i, j, val, rep])
            for k, val in (
                ("segment", other),
                ("serial", panel.SERIAL),
                ("joint", panel.JOINT),
            )
        },
    }
    if first is not None:
        need(result["exact_segment"] == (first == [None, None]), "unlocated divergence")
    return result


def compare(rows):
    return {k: one(rows, k) for k in rows if k[-1] < 2}
