"""Measure coverage of Dream's nominations by already adjudicated HTTP trials."""

from __future__ import annotations

from ironmule._experience_store import encode, sha

from . import dream_learning as learn
from . import dream_session, paired_watch

require = learn.require


def _response(rows, request):
    """Return one matching stored observation, irrespective of its historical order."""
    phase = request["phase"]
    if phase == "control":
        pool = [rows[0 if request["ordinal"] == 0 else 13]]
    elif phase == "open":
        pool = rows[1:7]
    else:
        pool = rows[7:13]
    matches = [r for r in pool if encode(r["plan"]) == encode(request["plan"])]
    require(len(matches) == 1, "unobserved intervention")
    return {"sample": matches[0]["sample"]}


def replay(state, champion, screen, model, *, ticket=None):
    """Check the very same bounded worker path on archival samples, without a GPU."""
    spec = dict(screen, rows=[])
    if ticket is not None:
        return dream_session.step(state, champion, spec, model, ticket=ticket)
    return dream_session.investigate(
        state,
        champion,
        spec,
        model,
        lambda _, request: _response(screen["rows"], request),
    )


def compare(state, name, index, study, screen, pair, model, *, ticket=None):
    champion = study["scope"]
    issued = replay(state, champion, screen, model, ticket=ticket)
    first, reverse = pair
    (proposal,) = learn.searches(model, first, dream_session.BUDGET)["dream"]
    order = proposal["order"]
    checked = learn.check(
        model,
        learn._open(first, order),
        proposal["forecast"],
        learn._open(reverse, order),
    )
    require(
        encode(issued["result"])
        == encode(dict(status="review", order=order, analysis=checked, **learn.DENY)),
        "different sequential selection",
    )
    selected = dream_session._design(champion, dict(screen, rows=[]))[checked["choice"]]
    trial = study["trials"][index]
    details = study["raw_recalculation"][index]
    require(
        details["decision"] == trial["event"]
        and trial["status"] == "veto"
        and details["qualified"] is False
        and details["correct"] == 636
        and [row["order"] for row in details["orders"]]
        == [list(o) for o in paired_watch.ORDERS],
        "unverified transfer",
    )
    match = encode(selected) == encode(trial["strategy"])
    return dict(
        name=name,
        block=index,
        ticket=issued["ticket"],
        order=order,
        choice=checked["choice"],
        proposed_plan=sha(encode(selected)),
        measured_plan=sha(encode(trial["strategy"])),
        exact_plan_match=match,
        recorded_verdict_for_selected_plan=trial["status"] if match else None,
        measured_orders_if_matched=[o["relative_gains"] for o in details["orders"]]
        if match
        else None,
        counterfactual_measured=False,
        **learn.DENY,
    )
