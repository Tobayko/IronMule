"""Replay an ordered offline experiment on the CPU with a caller-provided digest.

The caller supplies complete structural measurements. The digest checks
integrity, not authenticity. A hit always means a supplied *screen* pass.
Neither the portfolio nor this command can activate a policy, grant a
budget or qualify a workload. Only data enters this module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import fsum

from . import trial_random
from ._experience_store import encode, sha
from .trial_forecast import Forecaster, Proposal, Result, mix
from .trial_history import digest, integer, require
from .trial_portfolio import Portfolio, Search, weights

SCHEMA = "ironmule.structural-history/1"
LIMIT = 2 << 20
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


@dataclass(frozen=True, slots=True)
class Panel:
    name: str
    setup_ns: int
    results: tuple[Result, ...]

    def design(self):
        return [self.name, [v.proposal.wire() for v in self.results]]


def _result(row, domain, dim, width, slot_ns):
    require(type(row) is list and len(row) == 7)
    proposal, scope, image, margins, gain, passed, paid = row
    require(
        type(proposal) is list
        and len(proposal) == 3
        and type(proposal[2]) is list
        and type(margins) is list
        and len(proposal[2]) == dim
        and len(margins) == width
        and scope == domain
        and integer(paid, 1, slot_ns)
    )
    item = Proposal(*proposal[:2], tuple(proposal[2]))
    return Result(item, scope, image, tuple(margins), gain, passed, paid)


def _records(data, expected):
    require(
        type(data) is bytes
        and 0 < len(data) <= LIMIT
        and digest(expected)
        and sha(data) == expected
    )
    doc = json.loads(data)
    require(
        encode(doc) + b"\n" == data
        and type(doc) is dict
        and set(doc)
        == {
            "schema",
            "source",
            "target",
            "domain",
            "charge",
            "setup_ns",
            "slot_ns",
            "features",
            "criteria",
            "scale",
            "groups",
        }
        and doc["schema"] == SCHEMA
        and all(digest(doc[k]) for k in ("domain", "target", "source"))
        and doc["charge"] in ("build", "inspect")
        and integer(doc["features"], 1, 48)
        and integer(doc["criteria"], 1, 16)
        and integer(doc["scale"], 1, 65536)
        and integer(doc["setup_ns"], 0, 2**54)
        and integer(doc["slot_ns"], 1, 2**54)
        and (doc["charge"] == "build") == (doc["setup_ns"] == 0)
    )
    groups = doc.pop("groups")
    require(type(groups) is list and 2 <= len(groups) <= 32)
    result = []
    names = set()
    images = set()
    sources = set()
    previous = doc["source"]
    for entry in groups:
        require(
            type(entry) is dict
            and set(entry) == {"parent", "id", "panels"}
            and entry["parent"] == previous
            and type(entry["panels"]) is list
            and 1 <= len(entry["panels"]) <= 32
        )
        panels = []
        for record in entry["panels"]:
            require(type(record) is list and len(record) == 3)
            key, setup, rows = record
            require(
                type(key) is str
                and 0 < len(key) <= 64
                and all(t.isascii() and (t.isalnum() or t in "-./_") for t in key)
                and key not in names
                and integer(setup, int(doc["charge"] == "inspect"), doc["setup_ns"])
                and type(rows) is list
                and 2 <= len(rows) <= 12
                and len(images) + len(rows) <= 512
            )
            labels = tuple(
                _result(
                    v, doc["domain"], doc["features"], doc["criteria"], doc["slot_ns"]
                )
                for v in rows
            )
            names.add(key)
            for label in labels:
                require(
                    label.image not in images and label.proposal.source not in sources
                )
                images.add(label.image)
                sources.add(label.proposal.source)
            panels.append(Panel(key, setup, labels))
        previous = sha(encode([previous, entry["panels"]]))
        require(entry["id"] == previous)
        result.append(tuple(panels))
    return doc, tuple(result)


def _run(prefix, menu, values, rule):
    """No step can consult a measurement before committing to its index."""
    engine = Search(
        prefix,
        menu,
        mode=rule,
        slots=len(menu),
        allowance_ns=prefix.model.cap_ns * len(menu),
    )
    chosen = []
    while (ticket := engine.request()) is not None:
        chosen.append(ticket.index)
        engine.observe(ticket.ticket, values[ticket.index])
    require(engine.paused and not engine.cancelled)
    return tuple(chosen)


def _score(p, agents):
    menu = tuple(r.proposal for r in p.results)
    loss = {}
    for name in ("dream", "cold", "recent"):
        agent = agents[name]
        prior = weights(agent.losses)
        estimates = [mix(prior, agent.model.predict(x)).targets[0] for x in menu]
        loss[name] = fsum(
            (prob - int(r.passed)) ** 2
            for prob, r in zip(estimates, p.results, strict=True)
        )
    orders = {
        k: _run(
            agents.get(k, agents["dream"]),
            menu,
            p.results,
            "adaptive" if k in agents else k,
        )
        for k in METHODS[:-1]
    }
    series = {
        k: trial_random.measured(p.results, p.setup_ns, v) for k, v in orders.items()
    }
    series["uniform"] = trial_random.uniform(p.results, p.setup_ns)
    return series, orders, loss


def _report(doc, groups):
    def blank():
        return Portfolio(
            Forecaster(doc["domain"], doc["features"], doc["criteria"], doc["slot_ns"])
        )

    model = blank()
    final = None
    records = []
    paths = []
    error = []
    observed = 0
    witnesses = []
    cold = blank()
    for panels in groups:
        if final is not None:
            for p in panels:
                agents = {"dream": model, "recent": final, "cold": cold}
                series, orders, calibration = _score(p, agents)
                records.append(series)
                paths.append([p.name, orders])
                observed += len(p.results)
                error.append(calibration)
                witnesses.append(
                    {
                        "name": p.name,
                        "eligible": sum(v.passed for v in p.results),
                        "first_passing_position": {
                            k: next(
                                (
                                    j + 1
                                    for j, t in enumerate(order)
                                    if p.results[t].passed
                                ),
                                None,
                            )
                            for k, order in orders.items()
                        },
                    }
                )
        design = sha(encode([x.design() for x in panels]))
        outcomes = tuple(p.results for p in panels)
        model.study(design, outcomes)
        final = blank()
        final.study(design, outcomes)
    scores = {}
    for key in METHODS:
        points = [s[key][min(4, len(s[key])) - 1] for s in records]
        complete = fsum(x["best"] for s in records for x in s[key])
        hit = fsum(x["hit"] for x in points)
        cost = fsum(x["until_ns"] for x in points)
        scores[key] = {
            "area": complete * doc["scale"],
            "four_slot_hits": hit,
            "ns_to_first_if_hit": fsum(v["on_hit_ns"] for v in points) / hit
            if hit
            else None,
            "attempts_if_hit": fsum(v["first"] for v in points) / hit if hit else None,
            "ns_including_misses": cost,
            "ns_per_hit": cost / hit if hit else None,
            "brier": fsum(t[key] for t in error) / observed
            if key in error[0]
            else None,
        }
    guard = ("cold", "recent")
    lost = {
        k: [
            v["name"]
            for v in witnesses
            if (v["first_passing_position"][k] or 99)
            <= 4
            < (v["first_passing_position"]["dream"] or 99)
        ]
        for k in guard
    }
    wins = all(scores["dream"]["area"] > scores[k]["area"] + 1e-9 for k in METHODS[1:])
    reliable = all(scores["dream"]["brier"] <= scores[k]["brier"] for k in guard)
    return {
        "schema": "ironmule.structural-audit/1",
        "scope": "supplied_structural_screen_only",
        "source": doc["source"],
        "target": doc["target"],
        "charge": doc["charge"],
        "setup_ceiling_ns": doc["setup_ns"],
        "slot_ceiling_ns": doc["slot_ns"],
        "studies": len(groups),
        "panels": len(records),
        "warmup": len(model.model.rows) - observed,
        "evaluated": observed,
        "panels_with_hits": sum(v["eligible"] > 0 for v in witnesses),
        "paths": sha(encode(paths)),
        "comparison": scores,
        "lost": lost,
        "episodes": witnesses,
        "better_on_supplied_data": bool(wins and reliable and not any(lost.values())),
        "next": "pause",
        "adopt": False,
        "service_qualification": False,
        "launch_authorized": False,
        "device_execution": False,
        "g2": False,
        "production_training_labels": 0,
        "ttft": None,
        "throughput": None,
    }


def report(payload, expected):
    try:
        return _report(*_records(payload, expected))
    except (
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        UnicodeError,
        RecursionError,
    ) as exc:
        raise ValueError("invalid or incompatible structural history") from exc
