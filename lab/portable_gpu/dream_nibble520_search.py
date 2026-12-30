"""Blinded comparison across the committed load-order intervention."""

import math
from collections import Counter

from ironmule import expert_header as order
from ironmule import expert_race as race
from ironmule._experience_store import encode, sha
from ironmule.expert_transfer import Label, choices, require

SOURCE = "564296289d67b8634c2007c7d142d2518b6f7cd5b031ff0204632d7fb4a95db6"
PLAN = "78a04a6c98116acfed71a1949fad6eee8cad66f7487417e65ed7c8c39a5aa1de"
PANEL = (*order.ARMS, order.FIXED)


def prior(book, key):
    require(key in race.PANELS and sha(encode(book) + b"\n") == SOURCE)
    rows = []
    for action in choices(key[1] == "p", key[0]):
        info = book["labels"][action.key]
        row = Label(
            action,
            info["code"],
            tuple(info["sites"]),
            info["pressure"],
            tuple(info["lead"]),
            tuple(info["veto"]),
        )
        require(row.record() == info)
        rows.append(row)
    data = tuple(rows)
    order.check_prior(key, data)
    return data


def propose(book, protocol):
    require(sha(protocol) == PLAN)
    starts = {}
    reasons = Counter()
    for key in race.PANELS:
        rows = prior(book, key)
        starts[key] = {order.FIXED: order.fixed(rows).key}
        for name, n in order.ARMS.items():
            learner = order.Intervention(key[1] == "p", key[0], rows[:n])
            a, record = learner.choose()
            starts[key][name] = {"action": a.key, "prediction": record}
        for row in rows:
            reasons.update(row.veto)
    require(
        reasons == book["veto"]
        and len(reasons) > 0
        and all(r["winner"] is None for r in book["selected"].values())
    )
    # Count one failed opportunity per path's minimum margin, not one
    # vote per printed diagnostic. No active data, never a service label.
    by_cause = {
        "header": sum(n for code, n in reasons.items() if code.startswith("lead_")),
        "registers": reasons["pressure"],
        "length": sum(n for code, n in reasons.items() if code.startswith("loop_")),
    }
    require(by_cause["header"] > max(by_cause["length"], by_cause["registers"]))
    return {
        "panel": starts,
        "reason": by_cause,
        "intervention": "load_before_async_group",
        "origin": SOURCE,
        "max_purchases": 8,
        "approval": False,
        "service": False,
        "device": False,
        "grant": False,
    }


def compare(training, decision, book, key, responses, slot_ns):
    source = prior(book, key)
    require(tuple(r.action for r in responses) == tuple(r.action for r in source))
    old, trace = race.evaluate(training, key[1] == "p", key[0], responses, slot_ns)
    archive = {r.action: r for r in responses}
    known = {q.code: q for q in source}
    for r in responses:
        race.alias(known, r)
    scores = {}
    runs = {}
    for name in PANEL:
        charges = []

        def ask(a, ticket, charges=charges):
            require(
                a not in charges
                and len(charges) < 8
                and a in archive
                and len(ticket) == 64
            )
            charges.append(a)
            return archive[a]

        bought, log = order.run(key, name, source, ask)
        require(charges == [r.action for r in bought])
        pre = decision["panel"][key][name]
        if name == order.FIXED:
            require(log is None and len(bought) == 1 and charges[0].key == pre)
        else:
            require(
                log["history"][0]["forecast"] == pre["prediction"]
                and charges[0].key == pre["action"]
            )
        scores[name] = race.score(bought, old["oracle"], slot_ns)
        runs[name] = {"purchases": [x.key for x in charges], "trace": log}
    return old, trace, scores, runs


def judge(panels, results):
    baseline = race.summarize(panels)["policies"]
    require(
        set(panels) == set(results) == set(race.PANELS)
        and all(set(v) == set(PANEL) for v in results.values())
    )
    scores = {
        name: {
            "area": v["area"],
            "last": {k: p["best"]["8"] for k, p in v["panels"].items()},
        }
        for name, v in baseline.items()
    }
    for name in PANEL:
        scores[name] = {
            "area": math.fsum(item[name]["area"] for item in results.values()),
            "last": {k: item[name]["best"]["8"] for k, item in results.items()},
        }
    focus = scores["order_32"]
    wins = {
        name: focus["area"] > probe["area"]
        and all(focus["last"][k] >= val for k, val in probe["last"].items())
        for name, probe in scores.items()
        if name != "order_32"
    }
    return {
        "area_and_slot_eight": scores,
        "strictly_ahead": wins,
        "further_study": all(wins.values()),
        "prior_advantage": None,
        "transfer": None,
        "device": False,
        "grant": False,
        "service": False,
        "cost_per_qualified_improvement": None,
        "adopt": False,
    }
