"""Diagnose a failed selection prior. Never optimize its parameters on the test set."""

from fractions import Fraction
from itertools import permutations

from ironmule._experience_store import encode, sha

from . import dream_tile_memory as memory
from .dream_match import need

p = memory.p
review = memory.review
PARENT = "83d52be83f21bc10147a879dd970e8f2a5b71bbac12a666d0e9856fe73b5e8fa"


def path(rows, prior):
    trail = []
    for row in rows:
        i = review.choose(trail, prior)
        trail.append((i, Fraction(*row[i])))
    return [i for i, _ in trail], sum(v for _, v in trail) / len(rows)


def order_check(rows, prior):
    """Cross the input order within each stratum. Never re-fit, never add samples."""
    need(len(rows) == 6 and len(prior) == 3, "incomplete sensitivity")
    counts = {"better": 0, "worse": 0, "tied": 0, "same_actions": 0}
    for first in permutations(rows[:3]):
        for last in permutations(rows[3:]):
            order = first + last
            a, learned = path(order, prior)
            b, cold = path(order, ())
            counts["same_actions"] += a == b
            counts[
                "better" if learned > cold else "worse" if learned < cold else "tied"
            ] += 1
    return counts


def derive(lesson, evidence, plan):
    need(
        sha(encode(lesson)) == PARENT
        and lesson["evidence"] == sha(encode(evidence))
        and sha(encode(plan) + b"\n") == memory.PINS["plan.json"]
        and lesson["selection_prior_retired"]
        and not lesson["repeat_allowed"],
        "unsupported lesson",
    )
    report = evidence["report"]
    forecast = plan["forecast"]
    rows = [
        [memory.predict.sample(h) for h in r["histograms"]] for r in report["cases"][:6]
    ]
    scores = memory.predict.fit(forecast["rows"])
    ablations = {k: order_check(rows, scores[k]) for k in ("pooled", "layer", "half")}
    fixed = report["replay"]["visits"]
    need(
        fixed["dream"] == fixed["cold_ucb"]
        and not report["forecast_supported"]
        and report["stable_ranks"]
        and report["stable_paths"],
        "different diagnosis",
    )
    contrasts = []
    for r in report["cases"]:
        n = sum(sum(h[1:]) for h in r["histograms"])
        eligible = sum(sum(h[1:9]) for h in r["histograms"] if len(h) == 17)
        max_groups = 2 * n if r["pair"][0] == "copy" else n
        contrasts.append(
            {
                "pair": r["pair"],
                "active": n,
                "eligible": eligible,
                "logical_groups": max_groups,
                "adaptive_groups": max_groups - eligible,
            }
        )
    return {
        "post_hoc": True,
        "within_family_orders": 36,
        "new_observations": 0,
        "sensitivity": ablations,
        "same_measured_choices": True,
        "group_counts": contrasts,
        "copy_mechanism_speed_known": False,
        "retired": ["tile_selection_prior", "tile_layer_transfer"],
        "next": {
            "target": "native_device_projection_controls",
            "arms": list(memory.build.MODES),
            "includes_mixed_control": True,
            "requirements": lesson["next"]["require"],
            "fresh_only": True,
            "max_plans": 1,
            "allow_payment": False,
            "execute": False,
        },
        "service_change": False,
        "timing_eligible": False,
        **p.plan.DENY,
    }


def remember(store):
    with p.locked(store) as db:
        records = [
            p.plan.record(db, "tile_" + s) for s in ("lesson", "evidence", "claim")
        ]
        lesson, proof, claim = records
        need(
            all(records)
            and lesson["dependencies"]
            == [proof["id"], claim["id"], *claim["dependencies"]]
            and proof["dependencies"] == [claim["id"], *claim["dependencies"]],
            "broken claim",
        )
        result = derive(*(v["payload"] for v in records))
        p.plan.save(
            db,
            "tile_branch",
            p.scope("tile_branch"),
            result,
            [v["id"] for v in records],
        )
    return result
