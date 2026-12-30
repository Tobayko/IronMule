"""Reconstruct the physical row stream and attribute a delayed join before scoring."""

from itertools import pairwise
from statistics import fmean

from ironmule import join_timing
from ironmule._experience_store import encode, sha

from . import dream_pipe99_capture as cap

plan, p, need = cap.plan, cap.p, cap.need
FIELDS = {
    "calls",
    "claims",
    "counts",
    "done",
    "empty",
    "end",
    "frames",
    "get",
    "joined",
    "polls",
    "put",
    "received",
    "release",
    "render",
    "sent",
    "spec",
    "yield",
}


def order(*values):
    need(
        all(type(v) is int and v > 0 for v in values)
        and all(a < b for a, b in pairwise(values)),
        "clock order",
    )


def native(r, serial, keys):
    slots = {}
    claims = {}
    prev = r["received"]
    for k, s, a, b in r["claims"]:
        need(
            k in keys and k not in claims and type(s) is int and s == len(slots),
            "unexpected slot",
        )
        order(max(prev, r["render"][k][1]), a, b, r["end"])
        prev = b
        claims[k] = [a, b]
        slots[s] = k
    need(set(claims) == set(keys), "job not claimed")
    steps = dict.fromkeys(keys, 0)
    pairs = 0
    prev = r["received"]
    for begin, end, n, h, members, tokens in r["calls"]:
        order(prev, begin, end, r["end"])
        prev = end
        need(
            type(n) is int
            and type(members) is list
            and 0 < len(members) == len(set(members)) == len(tokens)
            and all(type(s) is int and s in slots for s in members),
            "invalid native output",
        )
        rows = []
        fresh = 0
        for s, t in zip(members, tokens, strict=True):
            k = slots[s]
            ids = serial["ids"][k]
            seq = serial["reference"][k][2]
            j = steps[k]
            need(
                j < len(seq)
                and type(t) is int
                and t == seq[j]
                and claims[k][1] < begin < end < r["frames"][k][j][0],
                "unattributed native pick",
            )
            if j:
                rows.append([seq[j - 1], len(ids) + j - 1, s, True])
            else:
                rows.extend([[v, i, s, i + 1 == len(ids)] for i, v in enumerate(ids)])
                fresh += 1
            steps[k] += 1
        need(len(rows) == n and sha(encode(rows)) == h, "physical prompt or slot drift")
        if fresh == 2:
            need(n == 298 and begin == r["calls"][0][0], "late or mixed grouping")
            pairs += 1
    need(
        all(v == 6 for v in steps.values())
        and encode(r["counts"])
        == encode({"calls": pairs, "prompts": pairs * 2, "rows": pairs * 298}),
        "incomplete native route",
    )
    return pairs == 1, claims


def inspect(r, spec, serial):
    panel, case, arm = spec
    tasks = plan.group(panel, case)
    keys = [t.key for t in tasks]
    need(
        set(r) == FIELDS
        and encode(r["spec"]) == encode(list(spec))
        and set(keys) == r["render"].keys() == r["frames"].keys() == r["done"].keys(),
        "unbound response",
    )
    cap.check(r, spec, serial)
    start, written = r["sent"]
    end = r["end"]
    order(start, written, end)
    order(start, r["received"], *r["render"][keys[0]], end)
    jobs = {}
    for task in tasks:
        k = task.key
        frames = r["frames"][k]
        done, h = r["done"][k]
        order(*r["render"][k], *(f[0] for f in frames), done, end)
        need(
            [v for _, _, v in frames] == [*task.expected, ""]
            and h == sha(encode(serial["ids"][k]))
            and all(type(t) is int for _, t, _ in frames),
            "changed text",
        )
        jobs[k] = [frames[0][0] - start, done - start]
    paired, claims = native(r, serial, keys)
    first_claim = r["claims"][0][2]
    first_call = r["calls"][0]
    polls = r["polls"]
    initial = [v for v in polls if v[0] < first_claim]
    need(
        initial
        and initial[-1][1] < first_claim
        and r["render"][keys[0]][1] < initial[0][0] < r["empty"] < initial[0][1],
        "unobserved first take",
    )
    retry = cap.exposed(r) and arm in "BC"
    need(len(initial) == 1 + retry, "invalid retry count")
    if retry and arm == "C":
        order(initial[0][1], *r["yield"], initial[1][0])
    else:
        need(r["yield"] is None, "unauthorized yield")
    prev = r["received"]
    joins = []
    for a, b, added in polls:
        order(prev, a, b, end)
        need(
            type(added) is list
            and all(b < call[0] or a > call[1] for call in r["calls"]),
            "admission during decode",
        )
        joins.extend((k, a, b) for k in added)
        prev = b
    first_return = initial[0][1]
    arrival = None
    own = None
    if case in ("I", "S"):
        need(
            not joins
            and all(r[k] is None for k in ("release", "joined", "put", "get"))
            and paired == (case == "I"),
            "unexpected inbox",
        )
        if case == "I":
            order(r["render"][keys[0]][1], *r["render"][keys[1]], initial[0][0])
    else:
        need(len(joins) == 1 and joins[0][0] == keys[1], "missing join")
        k, a, b = joins[0]
        order(a, r["get"], *r["render"][k], b, claims[k][0])
        if case == "E":
            order(r["empty"], r["release"], first_return)
        else:
            order(r["render"][keys[0]][1], r["release"], initial[0][0])
        order(r["joined"][1], end)
        arrival = join_timing.JoinTiming(
            r["release"],
            *r["joined"],
            r["put"],
            r["get"],
            r["render"][k][1],
            b,
            claims[k][0],
            first_return,
            first_claim,
            *first_call[:2],
        ).diagnose()
        need(
            paired == (arrival["early"] and case != "M"),
            "admission and native path disagree",
        )
        own = [t + start - r["joined"][0] for t in jobs[k]]
    return {
        "jobs": jobs,
        "leader": jobs[keys[0]],
        "own": own,
        "paired": paired,
        "retry": retry,
        "first_window_ns": first_claim - initial[0][0],
        "arrival": arrival,
        "native_lead": r["calls"][0][2],
        "visible_rate": len(keys) * 5e9 / max(t[1] for t in jobs.values()),
    }


def block(rows, spec, serial):
    panel, case, arms = spec
    arms_by_key = {
        k: inspect(r, (panel, case, k), serial) for k, r in zip(arms, rows, strict=True)
    }
    table = {}
    for k, sample in arms_by_key.items():
        jobs = sample["jobs"]
        worse = [
            sum(jobs[j][i] > arms_by_key[c]["jobs"][j][i] for j in jobs)
            for i in (0, 1)
            for c in "AX"
        ]
        table[k] = [
            *(max(j[i] for j in jobs.values()) for i in (0, 1)),
            sample["paired"],
            *worse,
        ]
        sample["clean"] = not any(worse) and all(
            sample["visible_rate"] >= arms_by_key[c]["visible_rate"] for c in "AX"
        )
        sample["leader_worse_both"] = all(
            sample["leader"][0] > arms_by_key[c]["leader"][0] for c in "AX"
        )
    return {"panel": panel, "case": case, "digest": table, "methods": arms_by_key}


def forecast(weights, held):
    errors = []
    queries = []
    for b in held:
        if b["case"] not in ("R", "E"):
            continue
        arms = b["methods"]
        eligible = [k for k in "BC" if arms[k]["retry"]]
        for k in eligible:
            y = int(arms[k]["paired"])
            errors.append(
                {
                    "method": (weights["prob"][k] - y) ** 2,
                    "pooled": (weights["pooled"] - y) ** 2,
                    "half": 0.25,
                }
            )
        if len(eligible) == 2 and weights["choice"]:
            policies = {
                "dream": weights["choice"],
                "grid": "BC"[len(queries) % 2],
                "tuner": weights["fastest"],
            }
            queries.append(
                {
                    "panel": b["panel"],
                    "case": b["case"],
                    "choices": policies,
                    "results": {
                        k: [
                            int(arms[k]["paired"]),
                            int(arms[k]["clean"]),
                            b["digest"][k][1],
                        ]
                        for k in eligible
                    },
                }
            )
    losses = (
        {k: fmean(e[k] for e in errors) for k in ("method", "pooled", "half")}
        if errors
        else None
    )

    def expected(method, i):
        return fmean(
            fmean(v[i] for v in q["results"].values())
            if method == "uniform"
            else q["results"][q["choices"][method]][i]
            for q in queries
        )

    scores = (
        {
            m: [expected(m, i) for i in range(3)]
            for m in ("dream", "grid", "tuner", "uniform")
        }
        if queries
        else None
    )
    return {
        "eligible": len(errors),
        "brier": losses,
        "matched": len(queries),
        "queries": queries,
        "scores": scores,
        "equal_spend": False,
        "predicts_grouping_only": True,
    }


def review(d, serial):
    plan.verify(serial)
    need(
        set(d) == {"train", "fit", "held", "scope", *p.plan.DENY}
        and d["scope"] == sha(encode(cap.mandate()))
        and all(d[k] is False for k in p.plan.DENY),
        "changed experiment",
    )

    def stage(first):
        return [
            block(b, s, serial)
            for b, s in zip(
                d["train" if first else "held"], plan.specs(first), strict=True
            )
        ]

    train = stage(True)
    fit = cap.fit(d["train"])
    need(encode(fit) == encode(d["fit"]), "changed train-only prediction")
    held = stage(False)
    raw = [r for b in d["train"] + d["held"] for r in b]
    need(
        all(a["end"] < b["sent"][0] for a, b in pairwise(raw)),
        "concurrent or reordered waves",
    )
    return {
        "train": train,
        "held": held,
        "score": forecast(fit, held),
        "native_calls": sum(len(r["calls"]) for r in raw),
        "responses": sum(len(r["done"]) for r in raw),
        "worker_only": True,
        **p.plan.DENY,
    }
