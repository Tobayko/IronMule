"""Consume one retrospective hypothesis. A rejection cannot become a dispatch rule."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_dispatch_audit as prior
from . import dream_utility_review as review

p, need = prior.p, review.need
PINS = {
    "forecast.md": "694fe1a998adcde5d655eab987cb1b15afaf678f4fa4602286f136a5d6c45602",
    "data.json": "42b469dcfe30245bdbcf5b245b281e4703ba4dda13c9be75a26e65682e8146b3",
    "check.py": "5f81a45ae4a666541ff17587ec03a3b9be3a2864df4272c41ee1adf3794106a6",
}


def files(folder):
    return {
        name: review.inputs._pinned(folder / name, pin) for name, pin in PINS.items()
    }


def parent(db):
    prior.binding(db)
    return [
        p.plan.record(db, "dispatch_" + name)["id"] for name in ("branch", "lesson")
    ]


def fixed():
    sources = p.scope(
        "utility_inputs",
        "utility_model",
        "utility_review",
        "utility_memory",
        "clock",
        "learning",
        "noise_http",
        "dispatch_audit",
    )
    for module in (
        review.inputs.history,
        review.inputs.mirror,
        review.inputs.width_oracle,
    ):
        path = p.ROOT / (module.__name__.split(".")[-1] + ".py")
        sources[str(path.relative_to(p.ROOT.parent.parent))] = sha(path.read_bytes())
    return {
        "scope": sources,
        "inputs": dict(PINS),
        "parent": prior.PARENT,
        "train": 4,
        "historical_test": 3,
        "late_transfer": 1,
        "independent_cards": 8,
        "opportunities": 6,
        "budget": ["four_openings", "four_anchor_durations"],
        "hypothesis": "coverage_and_ranking_improve",
        "require_all_devices_both_caps": True,
        "causal_proof": False,
        **p.plan.DENY,
    }


def claim(store, folder):
    with p.locked(store) as db:
        deps = parent(db)
        files(folder)
        plan = fixed()
        return p.claim(db, "utility_claim", plan["scope"], plan, deps)


def lesson(report):
    failures = {
        cap: [k for k, v in row["checks"].items() if not v]
        for cap, row in report["budgets"].items()
    }
    keep = not any(failures.values())
    need(keep is report["diagnostic_followup_only"], "inconsistent decision")
    reasons = {}
    for cap, row in report["budgets"].items():
        diagnoses = row["diagnoses"]
        reasons[cap] = {
            "limits": dict(Counter(r["bottleneck"] for r in diagnoses)),
            "panels_with_safe_action": sum(r["any_nonregression"] for r in diagnoses),
            "false_clear": sum(r["false_clear"] for r in diagnoses),
            "omitted_best": sum(r["coverage_error"] for r in diagnoses),
            "misranked": sum(r["ranking_error"] for r in diagnoses),
        }
    return {
        "report": sha(encode(report)),
        "failed": failures,
        "diagnosis": reasons,
        "retire": not keep,
        "do_not_refit_on_held_devices": True,
        "causal_proof": False,
        **p.plan.DENY,
    }


def analyze(blobs):
    need({k: sha(v) for k, v in blobs.items()} == PINS, "different evidence")
    report = review.evaluate(review.inputs.history._json(blobs["data.json"]))
    summary = lesson(report)
    empty = all(
        r["panels_with_safe_action"] == 0 for r in summary["diagnosis"].values()
    )
    branch = {
        "parent": prior.PARENT,
        "lesson": sha(encode(summary)),
        "selection_prior": None,
        "next": "change_action_family" if empty else "fresh_device_only",
        "direct_screen_only": True,
        "keep_dispatch_checks": list(prior.trace.CHANNELS),
        "unchanged_http_requirements": True,
        **p.plan.DENY,
    }
    return {"report": report, "lesson": summary, "branch": branch}


def remember(store, folder, *, restore=False):
    with p.locked(store) as db:
        deps = parent(db)
        blobs = files(folder)
        plan = fixed()
        scope = plan["scope"]
        need(
            restore is True or p.plan.record(db, "utility_claim"),
            "missing precommitment",
        )
        cid = p.plan.save(db, "utility_claim", scope, plan, deps)
        result = analyze(blobs)
        raw = encode(result["report"]) + b"\n"
        proof = p.plan.save(
            db,
            "utility_evidence",
            scope,
            {"report": sha(raw), "inputs": PINS, **p.plan.DENY},
            [cid, *deps],
            {**blobs, "report.json": raw},
        )
        lid = p.plan.save(
            db, "utility_lesson", scope, result["lesson"], [proof, cid, *deps]
        )
        p.plan.save(db, "utility_branch", scope, result["branch"], [lid, proof, cid])
        return result
