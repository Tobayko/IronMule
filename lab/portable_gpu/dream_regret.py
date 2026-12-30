"""Split archived search losses between missed settings and choices within them.

All risks use the same six-setting reverse frontier, including when a search
times out. Recomputing the frontier on the opened subset would change the
objective. The split describes outcomes and cannot identify causal effects.
"""

from decimal import Decimal
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_clock, dream_replay, dream_session, generation_bundle
from . import dream_learning as learn
from . import training_history as history


def _commit(model, first, costs):
    """Keep every random path's probability, even for identical censored prefixes."""
    fixed = learn.searches(model, first, dream_session.BUDGET)
    _, paths, forecasts = dream_clock._plans(model, first, tuple(map(Decimal, costs)))
    count = {
        name: [(tuple(p["order"]), p["forecast"]["choice"]) for p in variants]
        for name, variants in fixed.items()
    }
    timed = {}
    for name, (variants, trained) in paths.items():
        timed[name] = []
        for order, _, _ in variants:
            (plan,) = forecasts[tuple(sorted(order)), trained]
            timed[name].append((order, plan["forecast"]["choice"]))
    learn.require(count.keys() == timed.keys(), "different search methods")
    return {"equal_count": count, "elapsed": timed}


def _loss(risk, order, choice):
    learn.require(
        order
        and order[0] == 0
        and len(set(order)) == len(order)
        and all(type(i) is int and i in learn.ALL for i in order)
        and type(choice) is int
        and choice in order,
        "invalid search path",
    )
    best = min(risk)
    covered = min(risk[i] for i in order)
    return {
        "covered_best": int(covered == best),
        "best": int(risk[choice] == best),
        "coverage_cost": float(covered - best),
        "ranking_cost": float(risk[choice] - covered),
        "excess_log_cost": float(risk[choice] - best),
    }


def _score(plans, reverse):
    risk = learn._risk(learn._logs(reverse))
    return {
        name: learn._mean([_loss(risk, order, pick) for order, pick in variants])
        for name, variants in plans.items()
    }


def _average(rows):
    return {name: learn._mean([r[name] for r in rows]) for name in rows[0]}


def _evaluate(model, test, costs):
    decisions = [
        [
            _commit(model, first, times)
            for (first, _), times in zip(host, clock, strict=True)
        ]
        for host, clock in zip(test, costs, strict=True)
    ]
    # Finish both budgets across all cards before consulting any reverse cost.
    report = {"decisions_sha256": sha(encode(decisions))}
    for budget in ("equal_count", "elapsed"):
        cards = []
        blocks = []
        for i, host in enumerate(test):
            scores = []
            for j, (_, reverse) in enumerate(host):
                plans = decisions[i][j][budget]
                score = _score(plans, reverse)
                scores.append(score)
                ((order, choice),) = plans["dream"]
                blocks.append(
                    {
                        "host": i,
                        "block": j,
                        "order": order,
                        "choice": choice,
                        "same_order_as_grid": order == plans["grid"][0][0],
                        **score["dream"],
                    }
                )
            cards.append(_average(scores))
        report[budget] = {
            "dream_blocks": blocks,
            "hosts": cards,
            "overall": _average(cards),
        }
    return report


def replay(path=dream_replay.DATA):
    raw = generation_bundle._read(Path(path).absolute(), 65536)
    learn.require(sha(raw) == dream_replay.DIGEST, "compact data digest")
    source = history._json(raw)
    train, test = source["training"], source["test"]
    learn.require(
        source["index"] == dream_clock.INDEX
        and encode(source["actions"]) == encode(learn.ACTIONS)
        and source["metrics"] == list(learn.METRICS)
        and len(train) == 4
        and len(test) == 3
        and dream_session.BUDGET == 4,
        "changed comparison",
    )
    learn.mirror._prepare(train + test, set())
    return {
        "scope": "Post hoc direct probe analysis. Mean excess worst-axis log cost.",
        "data_sha256": dream_replay.DIGEST,
        "search_actions": dream_session.BUDGET,
        "elapsed_anchor_multiplier": dream_clock.MULTIPLIER,
        "elapsed_excludes": "setup, compilation, common reverse sweep and unrecorded overhead",
        "equal_billed_cost_verified": False,
        "new_gpu_runs": 0,
        "performance_evidence": False,
        **learn.DENY,
        **_evaluate(learn.fit(train), test, source["cost_ms"]),
    }


if __name__ == "__main__":
    print(encode(replay()).decode())
