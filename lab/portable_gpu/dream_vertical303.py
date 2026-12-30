"""Replay decisions from previously sealed forecasts; never train on the answers."""

from fractions import Fraction
from itertools import permutations
from statistics import median

from . import dream_vertical302 as learn
from .dream_match import need

M = learn.M
PPM = M.PPM
PAIRS = tuple(permutations(learn.ARMS, 2))


def replay(arms, policy, limit):
    need(type(limit) is int and limit in (1, 2), "invalid effort")
    if type(policy) is dict:
        first = policy["first"]
        branch = "on_win" if arms[first]["strict"] else "on_veto"
        proposals = (first, policy[branch])
    else:
        proposals = tuple(policy)
    need(
        1 <= len(proposals) <= 2
        and len(proposals) == len(set(proposals))
        and all(type(q) is int and q in learn.ARMS for q in proposals),
        "invalid policy",
    )
    optimum = max([0] + [v["score"] for v in arms if v["cost_ns"] <= M.CAP])
    time = spent = score = visits = first_id = completed = 0
    winner = None
    for q in proposals[:limit]:
        if spent >= M.CAP:
            break
        visits += 1
        trial = arms[q]
        spent += trial["cost_ns"]
        if spent > M.CAP:
            break
        completed += 1
        if trial["score"] > 0:
            if time == 0:
                time = spent
                first_id = visits
            if trial["score"] > score:
                score = trial["score"]
                winner = q
    need(score <= optimum, "oracle error")
    return {
        "hit": int(bool(time)),
        "first_ns": time,
        "trials": visits,
        "completed": completed,
        "first_attempt": first_id,
        "spent_ns": spent,
        "overrun": int(spent > M.CAP),
        "charged_ns": min(M.CAP, spent),
        "score": score,
        "oracle": optimum,
        "regret": optimum - score,
        "winner": winner,
    }


def summary(items):
    n = len(items)

    def total(k):
        return sum(row[k] for row in items)

    hits = total("hit")
    return {
        "searches": n,
        "hits": hits,
        "hit_ppm": round(PPM * Fraction(hits, n)),
        "avg_first_hit_ns": round(Fraction(total("first_ns"), hits)) if hits else None,
        "avg_first_attempt_milli": round(1000 * Fraction(total("first_attempt"), hits))
        if hits
        else None,
        "avg_total_ns": round(Fraction(total("spent_ns"), n)),
        "avg_charged_ns": round(Fraction(total("charged_ns"), n)),
        "ns_per_hit_including_failures": round(Fraction(total("spent_ns"), hits))
        if hits
        else None,
        "avg_attempts_milli": round(1000 * Fraction(total("trials"), n)),
        "completed": total("completed"),
        "overruns": total("overrun"),
        "regret_ppm": round(Fraction(total("regret"), n)),
        "score_ppm": round(Fraction(total("score"), n)),
        "oracle_ppm": round(Fraction(total("oracle"), n)),
        "min_score_ppm": min(r["score"] for r in items),
        "perfect": sum(r["regret"] == 0 and r["oracle"] > 0 for r in items),
    }


FORECASTS = "3815a4f327d3604fbe7f95e4f9edef806063d1d100c8d143f49114cc3227f1c0"


def calibration(rows, plans, model):
    errors = []
    for row in rows:
        case = plans[row["panel"]][model]
        for j, arm in enumerate(row["arms"]):
            guess = case["forecast"][j]
            correct = PPM * int(arm["strict"])
            errors.append(
                {
                    "first": j == case["first"],
                    "gain_ppm": guess["gain"] - arm["weak_ppm"],
                    "score_ppm": guess["score"] - arm["score"],
                    "cost_ns": guess["cost_ns"] - arm["cost_ns"],
                    "success_ppm": guess["success"] - correct,
                    "overconfident_veto": int(
                        not correct and guess["success"] > 900_000
                    ),
                }
            )

    def quality(es):
        return {
            "count": len(es),
            "mae": {
                k: round(Fraction(sum(abs(e[k]) for e in es), len(es)))
                for k in ("gain_ppm", "score_ppm", "cost_ns", "success_ppm")
            },
            "brier_ppm": round(
                Fraction(sum(e["success_ppm"] ** 2 for e in es), len(es) * PPM)
            ),
            "overconfident_veto": sum(e["overconfident_veto"] for e in es),
            "median_signed_gain_ppm": round(median(e["gain_ppm"] for e in es)),
            "score_bias_ppm": round(Fraction(sum(e["score_ppm"] for e in es), len(es))),
        }

    return {"all": quality(errors), "first": quality([e for e in errors if e["first"]])}


def evaluate(rows, forecasts):
    from ironmule._experience_store import encode, sha

    need(sha(encode(forecasts) + b"\n") == FORECASTS, "unfrozen decisions")
    need(
        tuple(row["panel"] for row in rows) == learn.EVALUATE,
        "missing or leaked validation",
    )
    plans = {d["panel"]: d for d in forecasts["cases"]}
    by_id = {r["panel"]: r for r in rows}
    stats = {}
    verdict = []
    for tag, ids in (
        ("related", M.data.SEEN),
        ("novel", M.data.NEW),
        ("joined", range(72, 78)),
        ("length", range(84, 96)),
    ):
        cells = [by_id[i] for i in ids]
        info = {key: calibration(cells, plans, key) for key in ("partial", "dream")}
        for bound in (1, 2):
            methods = {}
            for key in learn.POLICIES:
                observations = [
                    replay(row["arms"], policy, bound)
                    for row in cells
                    for policy in (
                        PAIRS if key == "random" else [plans[row["panel"]][key]]
                    )
                ]
                methods[key] = summary(observations)
            info[f"attempts_{bound}"] = methods
            if tag in ("related", "novel"):
                model = methods["dream"]
                rivals = {
                    key: (
                        model["regret_ppm"] < v["regret_ppm"]
                        and model["hit_ppm"] >= v["hit_ppm"]
                    )
                    for key, v in methods.items()
                    if key not in ("dream", "partial")
                }
                verdict.append(
                    {
                        "group": tag,
                        "limit": bound,
                        "better": rivals,
                        "progress_ppm": methods["partial"]["regret_ppm"]
                        - model["regret_ppm"],
                    }
                )
        stats[tag] = info
    return {
        "stats": stats,
        "comparisons": verdict,
        "contextual_advantage": all(all(s["better"].values()) for s in verdict),
        "extra_training_always_helped": all(s["progress_ppm"] > 0 for s in verdict),
        "attempt_cap": 2,
        "timer_cap_ns": M.CAP,
        "cost_scope": "kernel_wall_replay_including_controls",
        "different_hardware": None,
        "service_successes": None,
        "permit": False,
    }
