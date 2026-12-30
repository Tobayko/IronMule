"""Learning curves on complete held-out families, including decision loss."""

from itertools import combinations
from statistics import mean

from ironmule._experience_store import encode, sha

from . import dream_dense_learning as policy
from . import dream_dense_route as rule
from .dream_match import need

PLAN = "3d999f762aaee3f47b05de92b9de2e65723a71b88085609bed63aa699a1a18f0"
screen = rule.screen
load = screen.load
same = screen.same


def replay(table, options):
    """No allocation or selection based on an unpurchased test label."""
    history = []
    levels = {}
    for depth in range(4):
        rows = []
        for i, unseen in enumerate(policy.FAMILY):
            families = sorted(set(policy.FAMILY) - {unseen})
            for selected in combinations(families, depth):
                past = {
                    k: v for k, v in table.items() if policy.FAMILY[k[0]] in selected
                }

                def buy(k, left, i=i):
                    observation = table[i, k]
                    return observation if observation.elapsed <= left else None

                path = policy.trajectory("posterior", options, i, past, buy)
                # The oracle and regrets are scored after running the policy.
                best = max([0.0, *(table[i, k].saving for k in options)])
                best_valid = max(
                    [0.0, *(table[i, k].saving for k in options if table[i, k].success)]
                )
                safe = max(
                    [0.0, *(a["saving"] for a in path["actions"] if a.get("success"))]
                )
                rows.append(
                    {
                        "task": i,
                        "train": list(selected),
                        "examples": len(past),
                        "regret": best - path["best"],
                        "strict_regret": best_valid - safe,
                        "path": path,
                    }
                )
        need(len(rows) == (6, 18, 18, 6)[depth], "missing equal-budget task")
        counts = [r["examples"] for r in rows]
        errors = [a for r in rows for a in r["path"]["actions"] if "error" in a]
        wins = [r["path"]["first"] for r in rows if r["path"]["first"]]
        levels[str(depth)] = {
            "paths": len(rows),
            "examples": [min(counts), max(counts)],
            "hits": len(wins),
            "evaluations": len(errors),
            "regret": mean(r["regret"] for r in rows),
            "strict_regret": mean(r["strict_regret"] for r in rows),
            "mae": mean(abs(a["error"]) for a in errors) if errors else None,
            "brier": mean(a["brier"] for a in errors) if errors else None,
            "censored_ns": mean(
                r["path"]["first"][1] if r["path"]["first"] else r["path"]["cap"]
                for r in rows
            ),
            "mean_first_proposals": mean(v[0] for v in wins) if wins else None,
            "cost_ns_per_hit": sum(r["path"]["spent"] for r in rows) / len(wins)
            if wins
            else None,
            "inconsistent_worst": sum(
                a["forecast"]["worst"] > a["forecast"]["saving"] for a in errors
            ),
        }
        history.extend(rows)
    return levels, history


def report(raw):
    need(sha(raw["pre344.md"]) == PLAN, "unknown learning question")
    scores, series = screen.score(raw)
    same(load(raw, "scores342"), scores)
    same(load(raw, "series342"), series)
    decision = rule.decision(raw, scores)
    same(load(raw, "route343"), decision)
    lesson, paths, model = policy.lesson(raw, scores)
    same(load(raw, "learner342"), lesson)
    same(load(raw, "paths342"), paths)
    same(load(raw, "model342"), model.state())
    table = policy.matrix(scores)
    options = {
        i: policy.ir.Program(**v)
        for i, v in enumerate(load(raw, "programs340")["programs"], 1)
    }
    levels, history = replay(table, options)
    for k, index in (("posterior", "3"), ("no_prior", "0")):
        before = lesson["methods"][k]
        after = levels[index]
        need(
            all(
                abs(before[a] - after[b]) < 1e-10
                for a, b in (
                    ("regret", "regret"),
                    ("forecast_mae", "mae"),
                    ("brier", "brier"),
                    ("censored_ns", "censored_ns"),
                    ("cost_ns_per_hit", "cost_ns_per_hit"),
                )
            ),
            "different endpoint",
        )
        for i, t in enumerate([r for r in history if str(len(r["train"])) == index]):
            same(t["path"] | {"case": i, "regret": t["regret"]}, paths[k][i])
    # Full matrix observations remain available, even for vetoes.
    findings = {}
    for method in policy.METHODS:
        if method == "random":
            continue
        findings[method] = [
            {
                "first": t["first"],
                "best_margin": t["best"],
                "best_strict": max(
                    [0.0, *(a["saving"] for a in t["actions"] if a.get("success"))]
                ),
            }
            for t in paths[method]
        ]
    return {
        "hypotheses": PLAN,
        "score": decision["score"],
        "program": decision["program"],
        "design": rule.PLAN,
        "labels": model.count,
        "model": lesson["learner_state"],
        "episodes": sha(encode(history)),
        "history": levels,
        "paired_endpoints": findings,
        "search": lesson["methods"],
        "action": lesson["next"],
        "unseen_hardware": None,
        "service": None,
        "gpu": None,
        "runtime_default": False,
        "adopt": False,
        "g2": False,
        "usd": 0,
    }
