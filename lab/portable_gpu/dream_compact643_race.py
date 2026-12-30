"""Retrospective selection, equal time and equal slot controls on compact SM86 programs."""

from math import fsum

from ironmule import trial_random as random
from ironmule import trial_window as paced
from ironmule._experience_store import encode, sha

from . import dream_compact643_data as data
from . import dream_coverage598_search as race
from .dream_match import need
from .dream_pairs494_counters import same

METHODS = (*race.METHODS, "declared")
WINDOW = paced.Window(4, data.CAP, 3_000_000_000)


def statistics(distribution, base):
    n = sum(distribution.values())
    result = {}
    for i, k in enumerate(("hit", "used", "elapsed_ns")):
        result[k] = sum(w * event[i] for event, w in distribution.items()) / n
    result["elapsed_ns"] += base
    result["hit_ns"] = (
        sum(w * (event[2] + base) for event, w in distribution.items() if event[0]) / n
    )
    result["hit_trials"] = (
        sum(w * event[1] for event, w in distribution.items() if event[0]) / n
    )
    need(
        result["used"] <= WINDOW.slots
        and result["elapsed_ns"] <= base + WINDOW.allowance_ns,
        "window overflow",
    )
    return result


def compare(panel, training):
    need(
        panel.mode == "inspect"
        and race.labels.CAP[panel.mode] == data.CAP == WINDOW.cap_ns
        and data.FIXED == race.labels.COMMON[panel.mode],
        "unexpected clock",
    )
    before = {k: v.state for k, v in training.items()}
    menu = tuple(r.proposal for r in panel.results)
    trial = race.replay(panel, training)
    trial["curves"]["declared"] = random.measured(
        panel.results, panel.fixed_ns, panel.declared
    )
    timed = {}
    prescriptions = {}
    for k in METHODS:
        if k == "uniform":
            distribution = paced.uniform(panel.results, WINDOW)
        elif k == "declared":
            distribution = {paced.evaluate(panel.results, WINDOW, panel.declared): 1}
        else:
            policy = training[k] if k in race.LEARNED else training["dream"]
            mode = "adaptive" if k in ("dream", "cold", "recent") else k
            visible = set()

            def buy(ticket, seen=visible):
                need(
                    ticket.index not in seen
                    and ticket.ordinal == len(seen)
                    and ticket.source == menu[ticket.index].source,
                    "uncommitted inspection",
                )
                seen.add(ticket.index)
                return panel.results[ticket.index]

            result = paced.play(policy, menu, WINDOW, mode, buy)
            observed = [row[0] for row in result["trace"]]
            n = result["used"]
            need(
                n == len(visible) and observed == trial["purchases"][k]["selected"][:n],
                "lookahead or unstable prefix",
            )
            distribution = {(result["hit"], n, result["elapsed_ns"]): 1}
            prescriptions[k] = result
        timed[k] = statistics(distribution, panel.fixed_ns)
        need(timed[k]["hit"] <= trial["curves"][k][3]["hit"] + 1e-12, "extra attempt")
    same(before, {k: v.state for k, v in training.items()})
    return {
        "trial": trial,
        "timed": timed,
        "actions": prescriptions,
        "declared": list(panel.declared),
    }


def evaluate(panels):
    need(
        tuple(p.name for p in panels) == tuple(map(str, data.TAGS)),
        "missing compilation",
    )
    full = data.model()
    recent = None
    cold = data.model()
    log = []
    for panel in panels:
        boundary = len(full.model.rows)
        need(
            not cold.model.rows
            and all(
                r.image not in full.model.images
                and r.proposal.source not in full.model.sources
                for r in panel.results
            ),
            "repeated image or source",
        )
        run = None
        if recent:
            run = compare(
                panel,
                {"dream": full, "cold": cold, "recent": recent, "regression": full},
            )
        series = sha(encode(panel.design()))
        change = full.study(series, (panel.results,))
        recent = data.model()
        receipt = recent.study(series, (panel.results,))
        log.append(
            {
                "name": panel.name,
                "training": boundary,
                "review": run,
                "teaching": change,
                "recent": receipt,
            }
        )
    need(len(full.model.rows) == 60 and len(full.studies) == 8, "lost inspection")
    return {"domain": data.DOMAIN, "studies": log, "state": full.state}


def scores(records, method):
    trials = [r["trial"] for r in records]
    bound = fsum(item["oracle"] for item in trials)
    slots = {}
    for n in (1, 2, 4, 8):
        point = race._metric(trials, method, n)
        hits = point["hit"]
        slots[str(n)] = {
            "hit": hits,
            "regret": bound - point["best"],
            "first_trials": point["first"] / hits if hits else None,
            "until_ns": point["until_ns"],
            "trials": point["until"],
            "per_hit_ns": point["until_ns"] / hits if hits else None,
            "first_ns": point["on_hit_ns"] / hits if hits else None,
        }
    timed = [r["timed"][method] for r in records]
    hits = fsum(r["hit"] for r in timed)
    elapsed = fsum(r["elapsed_ns"] for r in timed)
    values = {
        "slots": slots,
        "area": fsum(
            v["best"] for trial in trials for v in trial["curves"][method][:4]
        ),
        "timed": {
            "hit": hits,
            "regret": bound - hits,
            "elapsed_ns": elapsed,
            "trials": fsum(r["used"] for r in timed),
            "first_ns": fsum(r["hit_ns"] for r in timed) / hits if hits else None,
            "first_trials": fsum(r["hit_trials"] for r in timed) / hits
            if hits
            else None,
            "per_hit_ns": elapsed / hits if hits else None,
        },
    }
    if method in race.LEARNED:
        errors = [err for trial in trials for err in trial["forecast_errors"][method]]
        actual = [
            err for trial in trials for err in trial["purchases"][method]["updates"]
        ]
        need(
            len(errors) == len(actual) == sum(t["choices"] for t in trials),
            "incomplete forecasts",
        )
        for group, deltas in (("cold_start", errors), ("progressive", actual)):
            labels = ("pass", "benefit", "cost", *data.MARGINS)
            need(all(len(v["error"]) == len(labels) for v in deltas), "lost feedback")
            values[group] = {
                "loss": fsum(v["loss"] for v in deltas) / len(deltas),
                "brier": fsum(v["brier"] for v in deltas) / len(deltas),
                "mae": {
                    k: fsum(abs(v["error"][i]) for v in deltas) / len(deltas)
                    for i, k in enumerate(labels)
                },
            }
    return values


def summarize(log):
    reviews = [p["review"] for p in log["studies"] if p["review"]]
    need(
        len(reviews) == 7 and sum(r["trial"]["choices"] for r in reviews) == 52,
        "unbalanced replay",
    )
    outcomes = {k: scores(reviews, k) for k in METHODS}
    latest = outcomes["dream"]
    ahead = {
        k: latest["area"] > v["area"]
        and latest["slots"]["4"]["hit"] >= v["slots"]["4"]["hit"]
        and latest["timed"]["hit"] >= v["timed"]["hit"]
        for k, v in outcomes.items()
        if k != "dream"
    }
    calibrated = all(
        latest[group][k] <= outcomes[a][group][k]
        for group in ("cold_start", "progressive")
        for k in ("loss", "brier")
        for a in ("recent", "cold")
    )
    panels = {
        p["name"]: {
            k: {
                "hit": p["review"]["trial"]["curves"][k][3]["hit"],
                "timed": p["review"]["timed"][k]["hit"],
            }
            for k in METHODS
        }
        for p in log["studies"]
        if p["review"]
    }
    return {
        "policy": outcomes,
        "panels": panels,
        "calibrated": calibrated,
        "ahead": ahead,
        "qualified": False,
        "may_rank": False,
        "training": 8,
        "held_out": 52,
        "positive_units": sum(r["trial"]["oracle"] for r in reviews),
        "recommendation": "independent_test_only"
        if calibrated and all(ahead.values())
        else "pause",
        "authority": "historical_static_screen",
        "unknown_hardware": None,
        "device": False,
        "grant": False,
        "service": False,
    }
