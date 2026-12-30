"""Chronological, purchase-limited replays of the two historical cost scopes."""

from math import fsum

from ironmule import trial_random as random
from ironmule._experience_store import encode, sha
from ironmule.trial_forecast import mix
from ironmule.trial_portfolio import Search, weights

from . import dream_coverage597_examples as labels
from .dream_match import need

METHODS = (
    "dream",
    "cold",
    "recent",
    "regression",
    "fixed",
    "ranking",
    "grid",
    "local",
    "uniform",
)
LEARNED = METHODS[:4]


def _calibration(model, menu, plain=False):
    """Lock the unconditional prediction for every option before reveal."""
    coeff = weights(model.losses)
    frozen = []
    for p in menu:
        views = model.model.predict(p)
        frozen.append(views["regression"] if plain else mix(coeff, views))
    return tuple(frozen)


def _run(history, strategy, menu, purchase):
    """Only this episode's next purchased response can change its order."""
    episode = Search(
        history,
        menu,
        mode=strategy,
        slots=len(menu),
        allowance_ns=len(menu) * history.model.cap_ns,
    )
    visited = []
    costs = []
    trace = []
    errors = []
    while (ticket := episode.request()) is not None:
        need(
            ticket.ordinal == len(visited) and ticket.index not in visited,
            "repeated payment",
        )
        visited.append(ticket.index)
        observed = purchase(ticket)
        correction = episode.observe(ticket.ticket, observed)
        if correction is not None:
            errors.append(correction)
        trace.append([ticket.ticket, episode.chain])
        costs.append(observed.elapsed_ns)
    need(
        not episode.cancelled
        and episode.paused
        and len(visited) == (1 if strategy == "fixed" else len(menu))
        and sum(costs) <= len(costs) * history.model.cap_ns,
        "incomplete search",
    )
    return {"selected": visited, "sequence": sha(encode(trace)), "updates": errors}


def replay(workload, training):
    """Observer owns complete labels. Each selector sees just the menu."""
    memo = {k: v.state for k, v in training.items()}
    menu = tuple(r.proposal for r in workload.results)
    setup = workload.fixed_ns
    mode = workload.mode
    predictions = {
        k: _calibration(training[k], menu, k == "regression") for k in LEARNED
    }
    declarations = {
        k: sha(encode([v.wire() for v in forecasts]))
        for k, forecasts in predictions.items()
    }
    bought = {}
    for key in METHODS[:-1]:
        withdrawn = set()

        def purchase(ticket, visible=withdrawn):
            need(
                ticket.index not in visible
                and ticket.reserved_ns == labels.CAP[mode]
                and menu[ticket.index].source == ticket.source
                and len(visible) == ticket.ordinal,
                "uncommitted inspection",
            )
            visible.add(ticket.index)
            return workload.results[ticket.index]

        rule = "adaptive" if key in ("dream", "cold", "recent") else key
        learner = training[key] if key in LEARNED else training["dream"]
        bought[key] = _run(learner, rule, menu, purchase)
        need(len(withdrawn) == len(bought[key]["selected"]), "lost payment")
    need(
        memo == {k: v.state for k, v in training.items()},
        "contaminated historical model",
    )
    curves = {
        k: random.measured(workload.results, setup, tuple(v["selected"]))
        for k, v in bought.items()
    }
    curves["uniform"] = random.uniform(workload.results, setup)
    oracle = max(v.utility for v in workload.results)
    common = labels.COMMON[mode]
    for series in curves.values():
        for j, q in enumerate(series):
            need(
                0 <= q["hit"] <= 1
                and -1e-10 <= q["best"] <= oracle + 1e-10
                and q["used"] <= j + 1
                and q["until_ns"] <= q["elapsed"] + 1e-3
                and q["elapsed"] <= common + (j + 1) * labels.CAP[mode],
                "unequal allowance",
            )
    errors = {}
    for k, forecasts in predictions.items():
        errors[k] = [
            f.errors(row.targets(labels.CAP[mode]))
            for f, row in zip(forecasts, workload.results, strict=True)
        ]
    return {
        "name": workload.name,
        "choices": len(menu),
        "setup": setup,
        "oracle": oracle,
        "training": memo,
        "predictions": declarations,
        "forecast_errors": errors,
        "design": sha(encode(workload.design())),
        "responses": sha(encode(workload.measurements())),
        "cost": {k: curve[-1]["elapsed"] for k, curve in curves.items()},
        "purchases": bought,
        "curves": curves,
    }


def chronology(data, mode):
    need(
        tuple(data) == labels.archive.STUDIES and mode in labels.CAP, "changed history"
    )
    full = labels.model(mode)
    cold = labels.model(mode)
    recent = None
    log = []
    for tag in data:
        panels = data[tag][mode]
        raw = tuple(g.results for g in panels)
        identity = sha(encode([g.design() for g in panels]))
        n = len(full.model.rows)
        if tag == labels.archive.STUDIES[0]:
            calls = []
        else:
            need(
                recent is not None
                and not cold.model.rows
                and n > 0
                and all(
                    r.image not in full.model.images
                    and r.proposal.source not in full.model.sources
                    for group in raw
                    for r in group
                ),
                "prior leakage",
            )
            training = {
                "dream": full,
                "recent": recent,
                "cold": cold,
                "regression": full,
            }
            calls = [replay(panel, training) for panel in panels]
        receipt = full.study(identity, raw)
        recent = labels.model(mode)
        one = recent.study(identity, raw)
        log.append(
            {
                "tag": tag,
                "history": n,
                "teaching": receipt,
                "recent": one,
                "calls": calls,
            }
        )
    return {
        "mode": mode,
        "observations": len(full.model.rows),
        "state": full.state,
        "studies": log,
        "cap_ns": labels.CAP[mode],
        "common_ns": labels.COMMON[mode],
    }


def _metric(records, key, slot):
    cells = [r["curves"][key][min(slot, r["choices"]) - 1] for r in records]
    return {k: fsum(v[k] for v in cells) for k in cells[0]}


def _scores(records, method):
    area = fsum(item["best"] for r in records for item in r["curves"][method])
    holdings = fsum(r["choices"] * r["oracle"] for r in records)
    metrics = {}
    for n in (1, 2, 4, 8):
        x = _metric(records, method, n)
        hit = x["hit"]
        metrics[str(n)] = {
            **x,
            "first_if_hit": x["first"] / hit if hit else None,
            "ns_if_hit": x["on_hit_ns"] / hit if hit else None,
            "ns_per_hit": x["until_ns"] / hit if hit else None,
            "regret": labels.VALUE * (fsum(r["oracle"] for r in records) - x["best"]),
        }
    result = {
        "area": area * labels.VALUE,
        "regret": (holdings - area) * labels.VALUE,
        "slots": metrics,
    }
    if method in LEARNED:
        errors = [err for row in records for err in row["forecast_errors"][method]]
        online = [err for row in records for err in row["purchases"][method]["updates"]]
        need(
            len(errors) == len(online) == sum(r["choices"] for r in records),
            "missing calibration",
        )
        labels_ = ("pass", "benefit", "cost", *labels.MARGINS)
        result["mae"] = {
            k: fsum(abs(t["error"][i]) for t in errors) / len(errors)
            for i, k in enumerate(labels_)
        }
        for key in ("brier", "loss"):
            result[key] = fsum(v[key] for v in errors) / len(errors)
            result["online_" + key] = fsum(v[key] for v in online) / len(online)
    return result


def summarize(log):
    def group(records):
        return {k: _scores(records, k) for k in METHODS}

    labels_ = {str(row["tag"]): row["calls"] for row in log["studies"] if row["calls"]}
    records = [v for panels in labels_.values() for v in panels]
    n = sum(v["choices"] for v in records)
    need(
        len(labels_) == 8
        and sum(row["history"] == 0 for row in log["studies"]) == 1
        and n == (44 if log["mode"] == "build" else 352),
        "unbalanced charges",
    )
    totals = group(records)
    ahead = {
        name: totals["dream"]["area"] > totals[name]["area"] + 1e-9
        for name in METHODS[1:]
    }
    calibration = {
        name: totals["dream"]["brier"] <= totals[name]["brier"]
        for name in ("cold", "recent")
    }
    dropped = {
        name: [
            r["name"]
            for r in records
            if r["curves"]["dream"][min(4, r["choices"]) - 1]["hit"]
            < r["curves"][name][min(4, r["choices"]) - 1]["hit"]
        ]
        for name in calibration
    }
    return {
        "totals": totals,
        "panels": {k: group(v) for k, v in labels_.items()},
        "episodes": len(records),
        "opportunities": sum(r["oracle"] > 0 for r in records),
        "responses": n,
        "ahead": ahead,
        "calibration": calibration,
        "dropped": dropped,
        "comparison_passed": all(ahead.values())
        and all(calibration.values())
        and not any(dropped.values()),
        "warmup": log["studies"][0]["teaching"]["size"],
        "state": log["state"],
    }
