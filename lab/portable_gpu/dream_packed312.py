"""Replay the frozen native selector on held data; preserve zeros and vetoes."""

from fractions import Fraction
from itertools import permutations

from ironmule._experience_store import encode, sha

from . import dream_packed311 as learn
from . import dream_vertical303 as prior
from .dream_match import need

M = learn.M
POLICIES = (
    "random",
    "grid",
    "coordinate",
    "fixed",
    "cold",
    "ridge",
    "local",
    "partial",
    "full",
)
ALL = tuple(permutations(M.CODES, 2))


def choices(record, models):
    fixed = models["full"]["fixed"]
    ranked = {
        "random": ALL,
        "grid": [(1, 2)],
        "coordinate": [(2, 1, 3)],
        "fixed": [(fixed,)],
        "cold": [(7, 2)],
    }
    for key in ("ridge", "local"):
        first = record["full"]["choices"][key]
        ranked[key] = [(first, *models["full"]["responses"][first - 1])]
    for key in ("partial", "full"):
        ranked[key] = [(record[key]["first"], *record[key]["after"])]
    return ranked


def run(observations, proposal, limit):
    need(
        type(limit) is int
        and limit in (1, 2)
        and len(observations) == 7
        and len(proposal) in (1, 2, 3)
        and all(type(v) is int and v in M.CODES for v in proposal)
        and proposal[0] not in proposal[1:],
        "invalid experiment",
    )
    first = proposal[0]
    planned = [first]
    if limit == 2 and len(proposal) > 1:
        branch = observations[first - 1]["strict"] if len(proposal) == 3 else False
        planned.append(proposal[1 + int(branch)])
    optimal = max(
        [0] + [v["score"] for v in observations if v["cost_ns"] <= M.CPUBUDGET]
    )
    visits = done = expense = won = first_id = best = 0
    winner = None
    for j in planned:
        if expense >= M.CPUBUDGET:
            break
        visits += 1
        obs = observations[j - 1]
        expense += obs["cost_ns"]
        if expense > M.CPUBUDGET:
            break
        done += 1
        if obs["score"] > best:
            if not won:
                won = expense
                first_id = visits
            best = obs["score"]
            winner = j
    need(best <= optimal, "impossible reward")
    return {
        "hit": int(bool(won)),
        "first_ns": won,
        "first_attempt": first_id,
        "trials": visits,
        "completed": done,
        "spent_ns": expense,
        "charged_ns": min(M.CPUBUDGET, expense),
        "overrun": int(expense > M.CPUBUDGET),
        "score": best,
        "winner": winner,
        "regret": optimal - best,
        "oracle": optimal,
    }


def errors(indices, table, forecasts, scope, method):
    groups = {"all": [], "first": []}
    for i in indices:
        case = forecasts[i][scope]
        for j, guess in enumerate(case[method]):
            obs = table[i][j]
            delta = guess["success"] - int(obs["strict"]) * M.PPM
            result = {
                "gain_ppm": guess["gain"] - obs["weak_ppm"],
                "score_ppm": guess["score"] - obs["score"],
                "cost_ns": guess["cost_ns"] - obs["cost_ns"],
                "brier_ppm": round(Fraction(delta**2, M.PPM)),
                "high_confidence_veto": int(
                    guess["success"] >= 900000 and not obs["strict"]
                ),
                "predicted_pass_but_failed": int(
                    guess["success"] >= 500000 and not obs["strict"]
                ),
            }
            groups["all"].append(result)
            if case["choices"][method] == j + 1:
                groups["first"].append(result)
    return {
        label: {
            "count": len(items),
            "gain_bias_ppm": learn.average([item["gain_ppm"] for item in items]),
            "mae": {
                k: learn.average([abs(item[k]) for item in items])
                for k in ("gain_ppm", "score_ppm", "cost_ns", "brier_ppm")
            },
            **{
                k: sum(item[k] for item in items)
                for k in ("high_confidence_veto", "predicted_pass_but_failed")
            },
        }
        for label, items in groups.items()
    }


def evaluate(held, forecasts, pin):
    need(
        sha(encode(forecasts) + b"\n") == pin
        and forecasts["policy"] == M.SEAL
        and forecasts["environment"] == M.verify.PLAN
        and not forecasts["permit"]
        and tuple(p["panel"] for p in held) == M.HELD,
        "unbound or incomplete comparison",
    )
    by_id = {row["panel"]: row["arms"] for row in held}
    plans = {row["index"]: row for row in forecasts["forecasts"]}
    need(
        tuple(plans) == M.HELD and len(forecasts["forecasts"]) == len(plans),
        "different held tasks",
    )
    policies = {i: choices(plans[i], forecasts["models"]) for i in plans}
    results = {}
    cases = []
    verdict = []
    for limit in (1, 2):
        history = {}
        for i in M.HELD:
            history[i] = {
                k: [run(by_id[i], a, limit) for a in policies[i][k]] for k in POLICIES
            }
            need(len(history[i]["random"]) == 42, "random coverage")
            cases.append(
                {
                    "panel": i,
                    "attempts": limit,
                    "comparison": {
                        k: prior.summary(v) if k == "random" else v[0]
                        for k, v in history[i].items()
                    },
                }
            )
        for tag in ("real", "equal", "short", "joined", "novel"):
            ids = M.GROUPS[tag]
            stats = {
                k: prior.summary([v for i in ids for v in history[i][k]])
                for k in POLICIES
            }
            results.setdefault(tag, {})["limit_" + str(limit)] = stats
            if tag in ("real", "novel"):
                model = stats["full"]
                verdict.append(
                    {
                        "group": tag,
                        "limit": limit,
                        "lower_loss_same_or_more_hits": {
                            k: (
                                model["regret_ppm"] < stats[k]["regret_ppm"]
                                and model["hit_ppm"] >= stats[k]["hit_ppm"]
                            )
                            for k in POLICIES[:5]
                        },
                        "additional_training_gain_ppm": stats["partial"]["regret_ppm"]
                        - model["regret_ppm"],
                    }
                )
    for tag, values in results.items():
        values["errors"] = {
            m: errors(M.GROUPS[tag], by_id, plans, "full", m)
            for m in ("ridge", "local")
        }
    accepted = (
        forecasts["models"]["full"]["contextual"]
        and forecasts["models"]["full"]["hits"] > 0
        and all(all(v["lower_loss_same_or_more_hits"].values()) for v in verdict)
    )
    return cases, {
        "summary": results,
        "verdict": verdict,
        "contextual_advantage": accepted,
        "learned_first_choice": forecasts["models"]["full"]["first_policy"],
        "acted_on_advice": False,
        "service_result": None,
        "permit": False,
        "next": "pause",
        "g2": False,
        "cost_usd": 0,
    }
