"""Reconstruct every batch from the cold requests and every streamed token."""

from itertools import pairwise

from ironmule._experience_store import encode, sha

from . import dream_ready_review as original
from . import dream_stream as p
from . import dream_stream_collect as collect

need = p.need
FIELDS = (original.WAVE - {"load", "direction"}) | {
    "seed",
    "case",
    "route",
    "polls",
    "takes",
    "kinds",
    "events",
}
EVENTS = {"accepted", "read", "parsed", "dequeued", "take", "render", "ready"}


def natural(x):
    return type(x) is int and x >= 0


def route(w, ids):
    jobs = w["jobs"]
    steps = dict.fromkeys(ids, 0)
    pairs = []
    first = {}
    need(type(w["route"]) is list and w["route"], "missing native execution")
    batches = []
    for i, (b, digest, keys, picks) in enumerate(w["route"]):
        need(
            natural(b)
            and type(keys) is list
            and 0 < len(keys) == len(set(keys))
            and set(keys) <= ids.keys()
            and type(picks) is list,
            "call members",
        )
        outputs = []
        rows = []
        fresh = []
        slots = []
        batches.append(b)
        for k in keys:
            j = jobs[k]
            s, n = j["slot"], steps[k]
            need(
                j["batch"] == b and n < len(j["tokens"]) and s not in slots,
                "native membership",
            )
            if n == 0:
                need(w["takes"][k] <= i, "native work before take")
                first[k] = i
                fresh.append(k)
                rows.extend(
                    [v, u, s, u == len(ids[k]) - 1] for u, v in enumerate(ids[k])
                )
            else:
                rows.append([j["tokens"][n - 1], len(ids[k]) + n - 1, s, True])
            outputs.append(j["tokens"][n])
            slots.append(s)
            steps[k] += 1
        if len(fresh) > 1:
            need(
                len(fresh) == 2 and len(ids[fresh[0]]) == len(ids[fresh[1]]),
                "unproven pairing",
            )
            pairs.append(sum(len(ids[k]) for k in fresh))
        need(
            sha(encode(rows)) == digest and encode(outputs) == encode(picks),
            "route or native picks",
        )
    need(
        all(steps[k] == len(jobs[k]["tokens"]) for k in ids)
        and batches == sorted(batches)
        and sorted(set(batches)) == list(range(w["batches"]))
        and encode(w["counts"])
        == encode({"calls": len(pairs), "prompts": 2 * len(pairs), "rows": sum(pairs)}),
        "accounting",
    )
    for a, b in pairwise(w["arrival"]):
        need(
            jobs[a]["batch"] <= jobs[b]["batch"]
            and (
                jobs[a]["batch"] != jobs[b]["batch"]
                or jobs[a]["slot"] != jobs[b]["slot"]
            ),
            "slot reuse",
        )
    return first


def timing(w, first):
    full = w["full"]
    calls = w["calls"]
    if full:
        need(
            w["events"].keys() == first.keys()
            and encode([[b, h, m, t] for b, _, _, h, m, t in calls])
            == encode(w["route"]),
            "trace signature",
        )
    else:
        need(w["events"] == {} and calls == [], "control carried clocks")
    polls = w["polls"]
    previous = 0
    markers = []
    for b, n, start, end in polls:
        need(
            natural(b) and natural(n) and b < w["batches"] and n <= len(w["route"]),
            "poll index",
        )
        markers.append((b, n))
        if full:
            need(
                original.ordered(
                    max(previous, calls[n - 1][2] if n else 0, 1),
                    start,
                    end,
                    calls[n][1] if n < len(calls) else w["elapsed"],
                ),
                "poll order",
            )
            previous = end
        else:
            need(start is end is None, "poll control")
    need(markers == sorted(markers), "poll sequence")
    for k, i in first.items():
        j, c = w["jobs"][k], w["clients"][k]
        b = j["batch"]
        n = w["takes"][k]
        kind = w["kinds"][k]
        need(
            kind in ("initial", "join")
            and natural(n)
            and n <= i
            and (
                n == next(idx for idx, step in enumerate(w["route"]) if step[0] == b)
                if kind == "initial"
                else (b, n) in markers
            ),
            "take placement",
        )
        if not full:
            continue
        ev = w["events"][k]
        need(
            set(ev) == EVENTS
            and original.ordered(
                c["sent"],
                ev["accepted"],
                ev["read"],
                ev["parsed"],
                j["submitted"],
                j["queued"],
                ev["dequeued"],
                j["dispatch"],
                ev["take"],
                ev["render"],
                ev["ready"],
                j["admit"],
                calls[i][1],
                calls[i][2],
                j["first"],
                j["worker"][0][0],
                c["first"],
            ),
            "server chronology",
        )
        need(
            (n == 0 or calls[n - 1][2] <= ev["take"]) and ev["take"] <= calls[n][1],
            "take clock",
        )
        if kind == "join":
            need(
                sum(
                    1
                    for batch, step, begin, end in polls
                    if batch == b
                    and step == n
                    and begin <= ev["dequeued"] <= j["dispatch"] <= end <= ev["take"]
                )
                == 1,
                "wrong join",
            )
    for b in range(w["batches"]):
        need(
            any(
                j["batch"] == b and w["kinds"][k] == "initial"
                for k, j in w["jobs"].items()
            ),
            "no initial job",
        )


def review(w, spec, tasks, ids, reference, seen):
    seed, case, arm = spec
    need(
        set(w) == FIELDS
        and w["seed"] == seed
        and w["case"] == case
        and w["arm"] == arm
        and w["full"] is (arm == "F")
        and w["lead"] == 2
        and natural(w["batches"])
        and w["batches"] in (1, 2)
        and len(ids) == 2
        and original.ordered(w["signal"], w["elapsed"], 65_000_000_000),
        "wave header",
    )
    need(
        all(w[k].keys() == ids.keys() for k in ("jobs", "clients", "takes", "kinds"))
        and sorted(w["arrival"]) == sorted(ids)
        and w["arrival"] == sorted(ids, key=lambda k: w["jobs"][k]["queued"]),
        "arrival",
    )
    for k in ids:
        original.identity(k, ids[k], w["jobs"][k], w["clients"][k], w["elapsed"], seen)
    need(collect.matches(w, tasks, reference), "serial mismatch")
    stats = original.verify_counts(w, ids)
    first = route(w, ids)
    timing(w, first)
    return stats


def signature(w):
    # No time measurements or random HTTP identities are matching features.
    return {
        **{
            k: w[k] for k in ("arrival", "kinds", "takes", "batches", "route", "counts")
        },
        "slots": {k: [j["batch"], j["slot"]] for k, j in w["jobs"].items()},
        "polls": [v[:2] for v in w["polls"]],
    }
