"""Audit execution independently of success, then compare the four value paths."""

import struct

from ironmule._experience_store import encode, sha

from . import dream_output_audit as prev
from . import dream_router_collect as study
from .dream_match import need

panel = study.panel
SHARED = (
    "ffn_gate-3",
    "ffn_up-3",
    "ffn_swiglu-3",
    "ffn_shexp-3",
    "shared_expert_gate-3",
    "ffn_shexp_gated-3",
)
PRE = ("attn_residual-3", "attn_post_norm-3")


def check_router(fields, workers):
    need(
        set(fields) == {"ids", "ids_digest", "workers"}
        and encode(fields["workers"]) == encode([workers, workers]),
        "worker decisions",
    )
    ids = fields["ids"]
    need(
        type(ids) is list
        and len(ids) == 8
        and all(type(x) is int and 0 <= x < 256 for x in ids)
        and len(set(ids)) == 8
        and sha(struct.pack("<8i", *ids)) == fields["ids_digest"],
        "invalid router ranks",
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
    for group, actions, positions in panel.schedule(mode, arm, rep == 1):
        need(len(positions) == len(group), "omitted outputs")
        taps = []
        for s, slot, start, n in group:
            need(used[s] < len(pair[s]["calls"]), "missing call")
            call = pair[s]["calls"][used[s]]
            used[s] += 1
            fields = {"span", "selected", "slot", "output", "spare"}
            need(
                set(call) == (fields | {"trace"} if probe else fields)
                and encode([call["slot"], call["span"], call["selected"]])
                == encode([slot, [start, n], positions])
                and prev.stamps(call["output"])
                and call["spare"] is None,
                "output ownership",
            )
            if probe:
                t = call["trace"]
                need("router" in t, "missing router")
                check_router(t["router"], len(group) - 1 + (actions >> 1))
                prev.check_trace(
                    {k: v for k, v in t.items() if k != "router"}, call["output"]
                )
                taps.append(t)
        if probe:
            prev.check_group(taps, group[0][3], 2 * (actions & 1))
    for count, stream in zip(used, pair, strict=True):
        need(
            set(stream) == {"calls", "decode"}
            and len(stream["calls"]) == count
            and len(stream["decode"]) == 2
            and all(map(prev.stamps, stream["decode"])),
            "unexpected continuation",
        )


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
                need(pair == prev.public(pairs[key]), "instrumentation drift")
    return pairs


def path(stream):
    # The logical stream travels between physical slots. Include rank order,
    # never dispatch telemetry, in numerical comparisons.
    return prev.path(stream), [c["trace"]["router"]["ids"] for c in stream["calls"]]


def same_slots(stream):
    return stream["decode"], [
        (c["span"], c["trace"], c["output"]) for c in stream["calls"]
    ]


def toggle(left, right):
    a, b = (r["calls"][0]["trace"] for r in (left, right))
    x, y = a["head"], b["head"]

    def unchanged(keys):
        return all(x[k] == y[k] for k in keys)

    return {
        "prefix": prev.prefix(a) == prev.prefix(b)
        and a["layers"] == b["layers"]
        and unchanged(PRE),
        "continuation": left["calls"][1:] == right["calls"][1:],
        "decode": left["decode"] == right["decode"],
        "shared": unchanged(SHARED),
        "scores": not unchanged(["ffn_moe_logits-3"]),
        "ids": a["router"]["ids"] != b["router"]["ids"],
        "weights": not unchanged(["ffn_moe_weights_norm-3"]),
        "norm": not unchanged(["result_norm"]),
        "output": not unchanged(["result_output"]),
        "argmax": left["calls"][0]["output"][1] != right["calls"][0]["output"][1],
    }


def comparison(arms, ref):
    matched = arms[ref]
    outputs = []
    for arm in panel.ARMS:
        pair = arms[arm]

        def endpoints(target, pair=pair):
            left = [prev.ends(s) for s in pair]
            right = [prev.ends(s) for s in arms[target]]
            return {
                "same": left == right,
                "argmax": [
                    [a[1] == b[1] for a, b in zip(x, y, strict=True)]
                    for x, y in zip(left, right, strict=True)
                ],
            }

        diff = []
        for x, y in zip(pair, matched, strict=True):
            a, b = x["calls"][0], y["calls"][0]
            diffs = prev.boundaries(a, b)
            diffs["ids"] = a["trace"]["router"]["ids"] != b["trace"]["router"]["ids"]
            diff.append(diffs)
        outputs.append(
            {
                "arm": arm,
                "exact": list(map(path, pair)) == list(map(path, matched)),
                "first": diff,
                "full": endpoints("serial"),
                "joint": endpoints("stock"),
                "segmented": endpoints(ref),
            }
        )
    contrasts = [
        [toggle(l, r) for l, r in zip(arms[p], arms[q], strict=True)]
        for p, q in zip(panel.ARMS[:2], panel.ARMS[2:], strict=True)
    ]
    return {"results": outputs, "toggles": contrasts}


def cases(pairs):
    out = []
    for wave, i, j in panel.KEYS:
        slots = []
        values = []
        for rep in (0, 1):
            arms = {
                a: p
                for (w, x, y, a, r), p in pairs.items()
                if (w, x, y, r) == (wave, i, j, rep)
            }
            slots.append(comparison(arms, panel.reference(wave)))
            values.append({k: list(map(same_slots, v)) for k, v in arms.items()})
        out.append(
            {
                "key": [wave, i, j],
                "stable": values[0] == values[1] and slots[0] == slots[1],
                "slots": slots,
            }
        )
    return out


def companions(pairs):
    changed = []
    for wave, s, i in panel.KEYS:
        for arm in (panel.reference(wave), *panel.ARMS):
            for rep in (0, 1):
                keys = [(wave, *((j, i) if s else (i, j)), arm, rep) for j in (0, 1)]
                if path(pairs[keys[0]][s]) != path(pairs[keys[1]][s]):
                    changed.append([wave, s, i, arm, rep])
    return changed
