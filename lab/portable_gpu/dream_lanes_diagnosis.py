"""Post-study counterfactual bound, anchored to the rejected lane study.

Holding the observed first decode duration fixed, would removing *all*
preceding work be enough? This does not predict a new schedule's duration.
"""

import argparse
import fcntl
import os
from pathlib import Path
from statistics import median

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_lanes as plan
from . import dream_lanes_clock as clock
from . import dream_lanes_study as study
from . import training_history

need = plan.require


def decompose(arms, i):
    a = arms["B"]["calls"][i][0]
    start, first = a
    c = min(plan.CONTROL, key=lambda x: arms[x]["calls"][i][0][1])
    before, reference = arms[c]["calls"][i][0]
    need(
        all(type(v) is int for v in (start, first, before, reference))
        and 0 < start < first
        and 0 < before < reference,
        "first call",
    )
    duration = first - start
    delta = duration - (reference - before)
    queue = start - before
    need(delta + queue == first - reference, "additivity")
    return {
        "control": c,
        "dispatch_delta_ns": queue,
        "call_delta_ns": delta,
        "first_delta_ns": first - reference,
        "optimistic_gap_ns": duration - reference,
        "call_reduction_needed": max(0, duration - reference) / duration,
    }


def summary(rows):
    misses = [r for r in rows if r["first_delta_ns"] > 0]
    blocked = [r for r in rows if r["optimistic_gap_ns"] > 0]
    return {
        "requests": len(rows),
        "slower": len(misses),
        "still_slower": len(blocked),
        "median_reduction_blocked": median(r["call_reduction_needed"] for r in blocked)
        if blocked
        else None,
        "max_reduction_needed": max(r["call_reduction_needed"] for r in rows),
    }


def diagnose(cells, files):
    groups = {lead: {length: [] for length in (55, 26)} for lead in (55, 26)}
    rows = []
    for f in study.FILES:
        rows.extend(training_history._json(files[f])["rows"])
    for row, cell in zip(rows, cells, strict=True):
        need(
            all(row[k] == cell[k] for k in ("seed", "lead", "order", "prompts")),
            "row mismatch",
        )
        arms = {r["arm"]: r for r in row["runs"]}
        need(
            set(arms) == set(cell["arms"])
            and all(
                sha(encode(r["calls"])) == cell["arms"][k]["trace"]
                for k, r in arms.items()
            ),
            "trace",
        )
        for i, length in enumerate((55, 26)):
            groups[(55, 26)[row["lead"]]][length].append(decompose(arms, i))
    by_lead = {
        str(k): {str(i): summary(rows) for i, rows in v.items()}
        for k, v in groups.items()
    }
    obstruction = all(by_lead[str(i)][str(i)]["still_slower"] > 0 for i in (55, 26))
    return {
        "by_lead": by_lead,
        "bound_requires_unchanged_call_durations": True,
        "dispatch_alone_insufficient_both_leads": obstruction,
        "next_hypothesis": "reduce_first_call_cost"
        if obstruction
        else "measure_dispatch",
        "post_hoc": True,
        "repeat_current_sweep": False,
        **plan.DENY,
    }


def audit(model, store):
    lessons = clock.audit(model, store)
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        (anchor,) = study.prior._records(db, "lanes.lessons")
        (pred,) = study.prior._records(db, "lanes.review")
        need(
            encode(lessons) == encode(anchor["payload"])
            and anchor["dependencies"] == [pred["id"]],
            "unlinked evidence",
        )
        cells = pred["payload"]["data"]["cells"]
        files = {
            name: db.read_artifact(
                study.prior._records(db, "lanes." + kind)[0]["id"], name
            )
            for kind, name in zip(study.NAMES[1:], study.FILES, strict=True)
        }
        report = diagnose(cells, files)
        scope = {
            "code": sha(Path(__file__).read_bytes()),
            "manifest": anchor["scope"]["manifest"],
        }
        kind = "lanes.bound"
        known = study.prior._records(db, kind)
        if known:
            r = known[0]
            need(
                r["dependencies"] == [anchor["id"]]
                and r["scope"] == scope
                and not r["artifacts"]
                and encode(r["payload"]) == encode(report),
                "conflicting bound",
            )
        else:
            db.append(kind, scope, report, dependencies=[anchor["id"]])
        db.verify()
        return report
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    print(encode(audit(args.model, args.store)).decode())


if __name__ == "__main__":
    main()
