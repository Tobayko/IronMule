"""Reconstruct row ownership and compare both reciprocal width interventions."""

import numpy as np
from ironmule._experience_store import encode

from . import dream_output_collect as study
from . import dream_sequence_audit as prev
from .dream_match import need

panel = study.panel
trace = study.worker.trace
early = trace.prior.old


def stamps(value):
    return type(value) is list and len(value) == 2 and all(map(prev.digest, value))


def named(row, spec):
    return (
        type(row) is dict
        and set(row) == set(spec)
        and all(map(prev.digest, row.values()))
    )


def check_trace(tap, output):
    need(
        set(tap) == {"edge", "layers", "all", "last", "head"}
        and len(tap["layers"]) == 3
        and named(tap["edge"], early.BOUNDARY + early.CACHE)
        and named(tap["all"], trace.FULL)
        and named(tap["last"], trace.FULL),
        "incomplete observations",
    )
    if output is None:
        need(tap["head"] is None, "invented output")
    else:
        need(
            named(tap["head"], trace.HEAD)
            and tap["head"]["result_output"] == output[0],
            "unbound output",
        )
    for which in ("last", "all"):
        need(tap[which]["Vcur-3"] == tap[which]["Vcur_view"], "value reshape")


def check_group(taps, n, policy):
    for b in range(3):
        layers = [t["layers"][b] for t in taps]
        ids = np.vstack([prev.layer_ids(x, n) for x in layers])
        counts, split = trace.prior.dispatch(ids, n, len(taps), policy)
        for i, layer in enumerate(layers):
            need(
                layer["split"] == trace.prior.bits(split)
                and layer["tiled"] == trace.prior.bits(counts[i] > 0),
                "wrong expert dispatch",
            )


def verify(key, row, probe):
    mode, _, _, arm, rep = key
    need(
        set(row) == {"key", "streams"}
        and encode(row["key"]) == encode(key)
        and len(row["streams"]) == 2,
        "wrong order or pair",
    )
    pair = row["streams"]
    used = [0, 0]
    for group, policy, positions in panel.schedule(mode, arm, rep == 1):
        taps = []
        for i, (s, slot, start, n) in enumerate(group):
            end = (i + 1) * n - 1
            need(used[s] < len(pair[s]["calls"]), "missing call")
            call = pair[s]["calls"][used[s]]
            used[s] += 1
            fields = {"span", "selected", "slot", "output", "spare"}
            need(
                set(call) == (fields | {"trace"} if probe else fields)
                and encode([call["slot"], call["span"], call["selected"]])
                == encode([slot, [start, n], positions]),
                "call ownership",
            )
            for name, index in (("output", end), ("spare", end - 1)):
                need(
                    stamps(call[name]) if index in positions else call[name] is None,
                    "wrong output mask",
                )
            if probe:
                check_trace(call["trace"], call["output"])
                taps.append(call["trace"])
        if probe:
            check_group(taps, group[0][3], policy)
    for count, stream in zip(used, pair, strict=True):
        need(
            set(stream) == {"calls", "decode"}
            and len(stream["calls"]) == count
            and len(stream["decode"]) == 2
            and all(map(stamps, stream["decode"])),
            "unexpected continuation",
        )


def public(pair):
    return [
        {
            "calls": [{k: v for k, v in c.items() if k != "trace"} for c in r["calls"]],
            "decode": r["decode"],
        }
        for r in pair
    ]


def reconcile(reader, stock):
    pairs = {}
    for probe, rows in ((True, reader), (False, stock)):
        keys = list(panel.jobs(probe))
        need(len(rows) == len(keys), "incomplete panel")
        for key, row in zip(keys, rows, strict=True):
            verify(key, row, probe)
            pair = row["streams"]
            if probe:
                pairs[key] = pair
                if key[-1] == 2:
                    need(pair == pairs[(*key[:-1], 0)], "unstable repetition")
            else:
                need(pair == public(pairs[key]), "stock drift")
    return pairs


def prefix(t):
    return [[x["stage"] for x in t["layers"]], t["edge"], t["all"], t["last"]]


def path(stream):
    return [
        [prefix(c["trace"]), c["trace"]["head"], c["output"]] for c in stream["calls"]
    ], stream["decode"]


def ends(stream):
    value = stream["calls"][-1]["output"]
    need(stamps(value), "unrequested endpoint")
    return [value, *stream["decode"]]


def boundaries(left, right):
    a, b = left["trace"], right["trace"]
    need(a["head"] and b["head"], "missing comparison")
    result = {}
    for i, (x, y) in enumerate(zip(a["layers"], b["layers"], strict=True)):
        for k in early.CHECKS:
            if x["stage"][k] != y["stage"][k]:
                result.setdefault("early", []).append([i, k])
    for key, order in (
        ("edge", early.BOUNDARY + early.CACHE),
        ("all", trace.FULL),
        ("last", trace.FULL),
        ("head", trace.HEAD),
    ):
        result[key] = [k for k in order if a[key][k] != b[key][k]]
    return result


def compare(pair, s):
    ref, adaptive, wide, narrow = (
        pair[k][s] for k in ("ref", "adaptive", "wide", panel.NARROW[s])
    )
    first, normal, widened, only = (
        x["calls"][0] for x in (ref, adaptive, wide, narrow)
    )
    base, dual, spare, solo = (c["output"] for c in (first, normal, widened, only))
    need(all(map(stamps, (base, dual, spare, solo))), "incomplete comparison")
    diff = boundaries(first, normal)
    prefix_equal = all(
        prefix(c["trace"]) == prefix(first["trace"]) for c in (normal, widened, only)
    )
    control = all(
        x["decode"] == ref["decode"] and path(x)[0][1:] == path(ref)[0][1:]
        for x in (adaptive, wide, narrow)
    )
    # Both single-output trials must preserve the OTHER stream too, including
    # all measured upstream tensors even when its first output was omitted.
    sibling = pair[panel.NARROW[1 - s]][s]
    unaffected = (
        sibling["calls"][0]["output"] is None
        and prefix(sibling["calls"][0]["trace"]) == prefix(normal["trace"])
        and sibling["decode"] == adaptive["decode"]
        and path(sibling)[0][1:] == path(adaptive)[0][1:]
    )
    joint, full = pair["joint"][s], pair["serial"][s]
    return {
        "different": dual != base,
        "delta": diff,
        "argmax_change": base[1] != dual[1],
        "head_first": diff["head"][0] if diff["head"] else None,
        "wide_changes": spare != base,
        "narrow_changes": solo != dual,
        "repair": dual != base and solo == base,
        "prefix_equal": prefix_equal,
        "control": control,
        "sibling": unaffected,
        "matched_width": path(narrow) == path(ref) and path(wide) == path(adaptive),
        "adaptive_exact": path(adaptive) == path(ref),
        "endpoints": {
            name: ends(adaptive) == ends(other)
            for name, other in (("segmented", ref), ("joint", joint), ("full", full))
        },
        "argmax": {
            name: [
                x[1] != y[1] for x, y in zip(ends(adaptive), ends(other), strict=True)
            ]
            for name, other in (("segmented", ref), ("joint", joint), ("full", full))
        },
        "segmentation_changed": ends(full) != ends(ref),
    }


def logical(stream):
    return path(stream), [c["spare"] for c in stream["calls"]]


def diagnose(pairs):
    cases = []
    for mode, i, j in study.prior.KEYS:
        ref = panel.reference(mode)
        arms = {k[3] for k in pairs if k[:3] == (mode, i, j)}

        def pick(rep, mode=mode, i=i, j=j, arms=arms, ref=ref):
            a = {arm: pairs[mode, i, j, arm, rep] for arm in arms}
            return {**a, "ref": a[ref]}

        orig, swap = pick(0), pick(1)
        stable = all(
            logical(x) == logical(y)
            for arm in arms
            for x, y in zip(orig[arm], swap[arm], strict=True)
        )
        outcomes = [[compare(a, s) for s in (0, 1)] for a in (orig, swap)]
        cases.append(
            {
                "key": [mode, i, j],
                "stable": stable and outcomes[0] == outcomes[1],
                "slots": outcomes,
            }
        )
    return cases


def partner_check(pairs):
    """Check actual stream values, even if a different companion gives the same label."""
    failed = []
    for mode, s, i in study.prior.KEYS:
        ref = panel.reference(mode)
        for arm in (ref, "adaptive", "wide", *panel.NARROW):
            for rep in (0, 1):
                keys = [(mode, *((j, i) if s else (i, j)), arm, rep) for j in (0, 1)]
                a, b = (logical(pairs[k][s]) for k in keys)
                if a != b:
                    failed.append([mode, s, i, arm, rep])
    return failed
