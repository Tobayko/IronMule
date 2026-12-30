"""Can the initial queue alone predict losing a pair on a different A6000?"""

from collections import defaultdict
from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_wave as plan
from . import dream_wave_archive as archive

need = plan.need
PROTOCOL = "1b255285c047be4f9d436816f3d6c3137393642535572f2d5525efec622db146"


def examples(studies, controls, length):
    by_device = defaultdict(list)
    for study in studies:
        for attempt in study["attempts"]:
            for period, counters in zip(
                attempt["rounds"], controls[attempt["trial"]], strict=True
            ):
                widths = [r[0] for r in period["mixed_requests"][0][:16]]
                for c in counters:
                    miss = archive._missing(widths, c["calls"], c["prompts"], c["rows"])
                    by_device[study["device"]].append(
                        (period["order"], int(c["depth"] > 1), int(length in miss))
                    )
    return dict(by_device)


def fit(train, held):
    need(set(train).isdisjoint(held) and len(train) >= 2, "device overlap")
    global_rate = (
        0.5 + sum(fmean(y for _, _, y in rows) for rows in train.values())
    ) / (len(train) + 1)
    rates = []
    for bucket in (0, 1):
        device_votes = []
        for rows in train.values():
            values = [y for _, x, y in rows if x == bucket]
            if values:
                device_votes.append(fmean(values))
        rates.append((sum(device_votes) + 2 * global_rate) / (len(device_votes) + 2))
    return {
        "pooled": global_rate,
        "depth": rates,
        "devices": len(train),
        "source": sha(encode(train)),
    }


def loss(model, rows):
    return {
        "depth": fmean((y - model["depth"][x]) ** 2 for _, x, y in rows),
        "pooled": fmean((y - model["pooled"]) ** 2 for _, _, y in rows),
        "flat": 0.25,
    }


def improves(scores):
    return scores["depth"] < min(scores["pooled"], scores["flat"])


def average(items):
    return {k: fmean(s[k] for s in items) for k in ("depth", "pooled", "flat")}


def evaluate(main, other):
    orders = archive.noise.margin.ORDERS

    def omit(device):
        return {k: v for k, v in main.items() if k != device}

    def group(held, predictor):
        out = {}
        for d, rows in held.items():
            model = predictor(d)
            out[d] = {
                "score": loss(model, rows),
                "by_order": {
                    k: loss(model, [r for r in rows if r[0] == k]) for k in orders
                },
            }
        return {
            "devices": len(held),
            "waves": sum(map(len, held.values())),
            "events": sum(y for rows in held.values() for _, _, y in rows),
            "score": average([s["score"] for s in out.values()]),
            "by_order": {
                k: average([s["by_order"][k] for s in out.values()]) for k in orders
            },
            "wins": sum(improves(s["score"]) for s in out.values()),
            "all_directions": all(
                improves(v) for s in out.values() for v in s["by_order"].values()
            ),
        }

    full = fit(main, set(other))
    oof = group(main, lambda d: fit(omit(d), {d}))
    ext = group(other, lambda _: full)
    robust = 0
    for d in main:
        model = fit(omit(d), set(other) | {d})
        perturb = group(other, lambda _, frozen=model: frozen)
        robust += int(perturb["all_directions"] and perturb["wins"] == len(other))
    return {
        "forecast": full,
        "leave_device_out": oof,
        "external": ext,
        "robust_omissions": robust,
        "research_only": robust == len(main)
        and ext["all_directions"]
        and all(
            improves(s["score"]) and all(map(improves, s["by_order"].values()))
            for s in (oof, ext)
        ),
    }


def review(projection, history):
    need(
        sha(encode(projection) + b"\n") == archive.PIN
        and sha(encode(history) + b"\n") == archive.noise.HISTORY,
        "forecast data",
    )
    out = {}
    for length in (31, 26):
        main, other = [
            examples(history[k], projection["controls"], length)
            for k in ("main", "separate")
        ]
        out[str(length)] = evaluate(main, other)
    return {
        "targets": out,
        "protocol": PROTOCOL,
        "further_research": all(s["research_only"] for s in out.values()),
        "rank_change": False,
        **plan.DENY,
    }
