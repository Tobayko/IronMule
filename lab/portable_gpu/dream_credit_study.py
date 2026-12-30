"""One precommitted retrospective diagnostic. Never grants another GPU attempt."""

from __future__ import annotations

import math
from collections import Counter

from ironmule import ttft_credit as credit, ttft_feedback as learn
from ironmule._experience_store import encode, sha

from . import dream_factor_onset as prior, dream_noise_http as http

p, need = prior.p, prior.need
PLAN = "b76af5aecd6dc98591349eb795ed98726bbf3211493591635729b5c191657aba"
ORACLE = "fbfb9eaf1fc11f87d118ea5074ceed20eec344461bdf2bd22e6af146947a2390"
ONSET = "f94531814d627b2b18213c5eafd85376cc6506b96a962059539e9ea36511ea18"
PANELS = ("mixed-short28", "mixed-wake29", "mixed-before30", "mixed-twin")
METRICS = (*credit.TIMES, "output_tps")


def commitment(db, folder, *, restore=False):
    proof = prior.memory.proof
    proof.pinned(folder, "protocol.md", PLAN)
    proof.pinned(folder, "oracle.py", ORACLE)
    onset = p.plan.record(db, "factor_onset")
    lesson = p.plan.record(db, "factor_lesson")
    need(
        onset
        and lesson
        and sha(encode(onset["payload"])) == ONSET
        and sha(encode(lesson["payload"])) == prior.PARENT
        and onset["dependencies"][0] == lesson["id"],
        "changed parent",
    )
    scope = p.scope("credit_study", "factor_onset", "noise_http")
    for path in (
        "ironmule/ttft_credit.py",
        "ironmule/ttft_feedback.py",
        "ironmule/ttft_policy.py",
        "lab/portable_gpu/generations.py",
        "lab/portable_gpu/generation_history.py",
        "lab/portable_gpu/paired_watch.py",
        "lab/portable_gpu/paired_35b.py",
    ):
        scope[path] = sha((p.ROOT.parent.parent / path).read_bytes())
    payload = {
        "plan": PLAN,
        "oracle": ORACLE,
        "source": http.HISTORY,
        "onset": ONSET,
        "forecast_any_blocked": True,
        "retrospective": True,
        **p.plan.DENY,
    }
    deps = [onset["id"], lesson["id"]]
    action = p.plan.save if restore else p.claim
    return action(db, "credit_claim", scope, payload, deps)


def expected():
    pins = http.inputs()["main"]
    history = {r["bundle"]: r for r in http.history()["main"]}
    return {
        name: [
            a["trial"] for a in history[pins[name]]["attempts"] if a["status"] == "veto"
        ]
        for name in PANELS
    }


def extract(archive):
    """Only for an archive already bound by its exact trial digest."""
    from . import paired_watch

    verdict = paired_watch.judge(archive)
    need(
        verdict["status"] == "veto"
        and [o["order"] for o in verdict["rounds"]] == list(credit.ORDERS),
        "changed independent verdict",
    )
    orders = []
    for o in verdict["rounds"]:
        rates = [
            [o["quality"][arm][metric] for arm in ("A", "B", "AA")]
            for metric in learn.CAPACITY
        ]
        rates.extend(
            [
                [
                    o["performance"][str(w)]["output_tps"][arm]
                    for arm in ("A", "candidate", "AA")
                ]
                for w in learn.LIVE_WIDTHS
            ]
        )
        orders.append(rates)
    return dict(
        trial=sha(encode(archive)),
        plan=archive["scope"]["strategy"],
        verdict=sha(encode(verdict)),
        rates=orders,
        periods=credit.project(archive)
        if "short_wave" in archive["scope"]["runtime"]
        else None,
    )


def evaluate(inputs, certificate):
    pins = expected()
    need(
        set(inputs) == set(pins) and sum(map(len, pins.values())) == 12,
        "changed coverage",
    )
    decisions = Counter()
    outcomes = {}
    reviews = {}
    for name in PANELS:
        records = inputs[name]
        need(
            [r["trial"] for r in records] == pins[name] and len(records) == 3,
            "changed trial order",
        )
        panel = []
        for r in records:
            rates = r["rates"]
            need(
                len(rates) == 2
                and all(
                    len(row) == len(learn.LIVE_CAPACITY)
                    and all(
                        len(group) == 3
                        and all(
                            type(v) in (float, int) and math.isfinite(v) and v > 0
                            for v in group
                        )
                        for group in row
                    )
                    for row in rates
                ),
                "bad rates",
            )
            panel.append((r["plan"], rates))
            if name == "mixed-twin":
                need(r["periods"] is None, "unexpected short intervention")
                continue
            result = credit.diagnose(r["periods"])
            need(result["confirmed_late"], "missing final-pair activation")
            outcomes[r["trial"]] = result["orders"]
        old = learn._live_warnings(panel)
        kept, detail = credit.review(panel, old, learn.LIVE_CAPACITY)
        decisions.update(row["decision"] for row in detail["decisions"])
        reviews[name] = {"prior": len(old), "retained": len(kept), **detail}
    need(
        len(outcomes) == 9 and encode(outcomes) == encode(certificate),
        "independent calculation disagrees",
    )
    groups = [[r["blocked"] for r in rows] for rows in outcomes.values()]
    counts = {m: sum(r[m] for pair in groups for r in pair) for m in METRICS}
    blocked = [sum(any(r.values()) for r in pair) for pair in groups]
    lesson = {
        "forecast_any_blocked": True,
        "observed_any_blocked": any(blocked),
        "orders_blocked": sum(blocked),
        "trials_blocked": sum(bool(v) for v in blocked),
        "both_orders_blocked": blocked.count(2),
        "orders_per_metric": counts,
        "transfers": dict(decisions),
        "causal_proof": False,
        "retire": True,
        "selection_prior": None,
        "retrospective": True,
        **p.plan.DENY,
    }
    return {"by_trial": outcomes, "by_panel": reviews, "lesson": lesson}
