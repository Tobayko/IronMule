"""Reconstruct every arm independently. Diagnostics never relax the gates."""

from collections import Counter
from statistics import fmean, median

from ironmule._experience_store import encode, sha

from . import dream_native_audit as audit
from . import dream_selective as trial

need = trial.need
grade = trial.native.grade
METRICS = (*grade.clocks.METRICS, "call55", "call26")


def value(arm, key):
    if key.startswith("call"):
        return arm["first_call_ns"][trial.WIDTHS.index(key[4:])]
    return arm["clock"][key]


def midpoint(arms, key):
    return (value(arms["A"], key) + value(arms["X"], key)) / 2


def _check_record(row, expected, tok, plan):
    seed, lead, order = expected
    tasks = trial.tasks(seed)
    ids = [trial.native.trace.render(tok, t) for t in tasks]
    signatures = [sha(encode(v)) for v in ids]
    need(
        [len(x) for x in ids] == [55, 26]
        and encode(row)
        == encode(
            {
                "seed": seed,
                "lead": lead,
                "order": order,
                "prompts": signatures,
                "runs": row["runs"],
            }
        ),
        "request or dispatch order",
    )
    arms = {}
    for arm, run in zip(order, row["runs"], strict=True):
        need(arm == run["arm"], "arm substitution")
        role = "B" if arm in trial.POLICY else arm
        arms[arm] = grade.run_stats(
            {**run, "arm": role}, role, lead, tasks, tok, trial.route(plan, arm)
        )
        need(run["ns"] <= plan["slot_ns"], "slot budget")
    return arms


def grade_trials(plan, reference, candidate, pin, tok):
    need(
        reference["cores"] == candidate["cores"]
        and len(reference["negative"]) == 2
        and len(set(reference["negative"])) == 1
        and all(type(t) is int and 0 <= t < tok.n_vocab for t in reference["negative"]),
        "negative sentinel",
    )
    seen = set()
    identities = [{}, {}]
    answers = {}
    totals = {k: Counter() for k in (*trial.ARMS, "R")}
    cells = []
    for data, ref, digest in (
        (reference, True, trial.native.build.LIBS["ggml-cpu"]),
        (candidate, False, pin),
    ):
        need(
            encode(data)
            == encode(
                {
                    **grade.header(data, digest),
                    "plan": sha(encode(plan)),
                    "negative": reference["negative"],
                    "rows": data["rows"],
                }
            ),
            "header drift",
        )
        for row, expected in zip(data["rows"], trial.schedule(ref), strict=True):
            arms = _check_record(row, expected, tok, plan)
            seed, lead, order = expected
            for i, h in enumerate(row["prompts"]):
                need(identities[i].setdefault(h, seed) == seed, "reused task")
            if ref:
                control = arms["R"]
                answers[seed, lead] = control, row["runs"][0]["tokens"]
                if (seed, 1 - lead) in answers:
                    need(
                        answers[seed, 1 - lead][0]["reply"] == control["reply"],
                        "unstable reference",
                    )
            baseline, tokens = answers[seed, lead]
            for arm, run in zip(order, row["runs"], strict=True):
                a = arms[arm]
                need(a["trace"] not in seen, "copied clock")
                seen.add(a["trace"])
                totals[arm].update(
                    answers=2,
                    correct=sum(a["correct"]),
                    tokens=a["tokens"],
                    hits=sum(a["hits"]),
                )
                for old, new, x, y in zip(
                    tokens,
                    run["tokens"],
                    baseline["correct"],
                    a["correct"],
                    strict=True,
                ):
                    totals[arm][audit.classify(old, new, x, y)] += 1
            if ref:
                continue
            outcomes = {
                key: grade.contrast(
                    {"A": arms["A"], "X": arms["X"], "B": arms[key]}, baseline
                )
                for key in trial.POLICY
            }
            cells.append(
                {
                    "seed": seed,
                    "lead": lead,
                    "order": order,
                    "arms": arms,
                    "outcomes": outcomes,
                }
            )
    need(all(len(v) == len(trial.SEEDS) for v in identities), "task count")
    return cells, {k: dict(v) for k, v in totals.items()}


def estimates(rows, plan, arm, *, faster=False):
    """Report one balanced error per independent task, plus both lead directions."""
    results = {}
    for lead in (0, 1):
        observations = [r for r in rows if r["lead"] == lead]
        predictions = plan["predictions"][str(lead)][arm]
        scores = {}
        for k in METRICS:
            delta = [
                (
                    r["outcomes"][arm]["ratios"][k]
                    if faster
                    else value(r["arms"][arm], k) / midpoint(r["arms"], k)
                )
                for r in observations
            ]
            pred = predictions["propagated"][k]
            own = predictions["own_only"].get(k)
            paired = []
            for seed in trial.SEEDS:
                group = [
                    v
                    for r, v in zip(observations, delta, strict=True)
                    if r["seed"] == seed
                ]
                need(len(group) == 2, "paired reversal")
                paired.append(fmean(group))
            scores[k] = {
                "estimate": pred,
                "median": median(delta),
                "per_seed": paired,
                "mae": fmean(abs(x - pred) for x in paired),
                "null_mae": fmean(abs(x - 1) for x in paired),
                "own_mae": None if own is None else fmean(abs(x - own) for x in paired),
                "faster_seeds": sum(x < 1 for x in paired),
            }
        results[trial.WIDTHS[lead]] = scores
    return results


def contrast(rows):
    """Estimate the two main effects and interaction in each balanced seed pair."""
    result = {}
    for lead in (0, 1):
        stats = {}
        for k in METRICS:
            paired = []
            for seed in trial.SEEDS:
                arms = [
                    r["arms"] for r in rows if (r["lead"], r["seed"]) == (lead, seed)
                ]
                need(len(arms) == 2, "matched arms")
                normal = fmean(midpoint(a, k) for a in arms)
                short, long, both = (
                    fmean(value(a[t], k) for a in arms) / normal for t in "SLB"
                )
                paired.append(
                    {
                        "short_only": short - 1,
                        "long_only": long - 1,
                        "short_given_long": both - long,
                        "long_given_short": both - short,
                        "short_main": (short - 1 + both - long) / 2,
                        "long_main": (long - 1 + both - short) / 2,
                        "interaction": both - short - long + 1,
                        "control_spread": fmean(
                            abs(value(a["A"], k) - value(a["X"], k)) for a in arms
                        )
                        / normal,
                    }
                )
            stats[k] = {
                field: {
                    "median": median(r[field] for r in paired),
                    "negative": sum(r[field] < 0 for r in paired),
                }
                for field in paired[0]
            }
        result[trial.WIDTHS[lead]] = stats
    return result


def analyze(plan, cells, totals):
    need(
        [(r["seed"], r["lead"], r["order"]) for r in cells] == list(trial.schedule()),
        "coverage",
    )
    summary = {}
    for arm in trial.POLICY:
        results = [r["outcomes"][arm] for r in cells]
        failures = Counter(k for item in results for k in item["losses"])
        summary[arm] = {
            "veto": dict(failures),
            "passing": sum(not r["losses"] for r in results),
            "control_ratios": {
                trial.WIDTHS[i]: {
                    k: median(
                        r["outcomes"][arm]["ratios"][k] for r in cells if r["lead"] == i
                    )
                    for k in METRICS
                }
                for i in (0, 1)
            },
            "forecast": estimates(cells, plan, arm),
            # Same denominator as the preceding generation. Sensitivity only.
            "against_faster": estimates(cells, plan, arm, faster=True),
        }
    return {
        "arms": summary,
        "effect": contrast(cells),
        "totals": totals,
        "result": "reject" if summary["S"]["veto"] else "further_study_only",
        "remaining": 0,
        "cells": cells,
        **trial.DENY,
    }
