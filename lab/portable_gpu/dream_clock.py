"""Sensitivity of the mirrored Dream comparison to a shared direct-probe clock.

The archive contains elapsed milliseconds for the measured waves. It does
not include all setup costs, compilation or billed accelerator time. The
reverse sweep is the common evaluation set and never pays for a search.
"""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
from io import BytesIO
from itertools import permutations
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_learning as learn
from . import generation_bundle, load_advice
from . import training_history as history

INDEX = "200b9ebb21cc6611eb2fb7addb7f42b00ad5abee6779d3a682d13d389e31bc9d"
PERMUTATIONS = tuple(permutations(learn.ALL[1:]))
MULTIPLIER = 4
require = learn.require


def _costs(screen):
    """Charge each wave only once. First-token and decode times overlap elapsed."""
    costs = {}
    for entry in screen["rows"][1:7]:
        plan, sample = entry["plan"], entry["sample"]
        key = (plan["stripe_map"][0], plan["packed"])
        require(
            key in learn.ACTIONS
            and plan["stripe_map"] == [key[0]] * 3
            and key not in costs,
            "ambiguous mirrored plan",
        )
        mixed = sample["mixed"]
        values = [*sample["elapsed"], *mixed["elapsed"], mixed["stagger"]["elapsed"]]
        require(
            len(sample["elapsed"]) == 10
            and len(mixed["elapsed"]) == 2
            and all(type(t) in (float, int) and 0 < t < 1e6 for t in values),
            "invalid elapsed time",
        )
        costs[key] = sum((Decimal(str(t)) for t in values), Decimal(0))
    require(len(costs) == len(learn.ACTIONS), "missing elapsed measurements")
    return tuple(costs[a] for a in learn.ACTIONS)


def _clock(root, name, pin, test, *, on_block=None):
    folder = root / f"mixed-{name}" / "analysis"
    # The canonical reader verifies audit, all four cumulative receipts,
    # claims, control order, extraction, oracle and active parent.
    device, stamps, _, observed = history._read_study(folder, pin, direct=True)
    require(encode(observed) == encode(test), "different paired observations")
    raw = generation_bundle._read(folder / "measurement.json")
    require(sha(raw) == pin, "changed study")
    study = history._json(raw)
    costs = []
    for transfer, stamp, pair in zip(
        load_advice._BUNDLES[1:], stamps[1:], test, strict=True
    ):
        data = generation_bundle._read(folder / transfer, generation_bundle._MAX_TOTAL)
        require(sha(data) == study["transfers"][transfer], "changed clock receipt")
        with ZipFile(BytesIO(data)) as archive:
            screen = history._json(archive.read(f"{stamp}/screen.json"))
        require(
            encode(learn.mirror.extract(screen, study["scope"])) == encode(pair),
            "elapsed data does not belong to paired study",
        )
        costs.append(_costs(screen))
        if on_block is not None:
            on_block(name, len(costs), deepcopy(study), screen, deepcopy(pair))
    return device, costs


def _open(model, first, costs, budget, policy):
    """Stop at the first incomplete probe. Never skip it to buy a cheaper one."""
    opened, elapsed = {}, Decimal(0)
    while len(opened) < len(learn.ALL) and elapsed < budget:
        n = len(opened)
        if policy == "dream":
            index = learn.next_test(model, opened)
        elif policy == "coordinate":
            index = learn._coordinate(opened, n + 1)[n]
        else:
            index = policy[n]
        require(
            index in learn.ALL and index not in opened and (n or index == 0),
            "unpaid action",
        )
        if elapsed + costs[index] > budget:
            return tuple(opened), elapsed, True
        elapsed += costs[index]
        opened[index] = first[index]
    return tuple(opened), elapsed, False


def _plans(model, first, costs):
    require(
        len(first) == len(costs) == len(learn.ALL)
        and all(isinstance(t, Decimal) and t.is_finite() and t > 0 for t in costs),
        "incomplete clock",
    )
    budget = costs[0] * MULTIPLIER

    def trace(policy):
        return _open(model, first, costs, budget, policy)

    prior = model["prior"][1]
    history_order = sorted(learn.ALL[1:], key=lambda i: (max(prior[i]), i))
    dream = [trace("dream")]
    grid = [trace(learn.ALL)]
    random = [trace((0, *order)) for order in PERMUTATIONS]
    paths = {
        "dream": (dream, True),
        "no_meta": (dream, False),
        "grid": (grid, False),
        "no_targeting": (grid, True),
        "coordinate": ([trace("coordinate")], False),
        "historical": ([trace((0, *history_order))], False),
        "random": (random, False),
        "random_with_meta": (random, True),
    }
    # Cache identical subsets for computation only. Each permutation keeps
    # its original probability, even when it timed out in the same position.
    forecasts = {}
    for variants, trained in paths.values():
        for order, _, _ in variants:
            ids = tuple(sorted(order))
            if (ids, trained) in forecasts:
                continue
            points = learn._open(first, ids)
            pred = learn.forecast(model, points)
            if not trained:
                values = learn._values(points)
                pred["choice"] = learn._choice(values)
                pred["expected"] = [values[i].tolist() for i in ids]
                pred["model"] = "repeat-first"
            require(pred["choice"] in ids, "unobserved choice")
            forecasts[ids, trained] = [{"order": list(ids), "forecast": pred}]
    return budget, paths, forecasts


def _mean(values):
    # An anchor alone gives no forecast error for a treatment.
    return {
        key: None
        if any(v[key] is None for v in values)
        else fmean(v[key] for v in values)
        for key in values[0]
    }


def _score(plan, reverse):
    budget, paths, forecasts = plan
    ranked = learn.score({k: v for k, v in forecasts.items() if len(k[0]) > 1}, reverse)
    if len(ranked) != len(forecasts):
        risk = learn._risk(learn._logs(reverse))
        for key in forecasts.keys() - ranked.keys():
            ranked[key] = {
                "best": int(risk[0] == min(risk)),
                "worse_than_anchor": 0,
                "excess_log_cost": float(risk[0] - min(risk)),
                "absolute_log_error": None,
            }
    result = {}
    for method, (variants, trained) in paths.items():
        scores = []
        for order, elapsed, interrupted in variants:
            scores.append(
                {
                    **ranked[tuple(sorted(order)), trained],
                    "opened": len(order),
                    "spent_ms": float(budget if interrupted else elapsed),
                    "completed_ms": float(elapsed),
                    "timed_out": int(interrupted),
                }
            )
        result[method] = _mean(scores)
    return result


def compare(root, model, test, *, on_block=None):
    """Run after checking the frozen, device-disjoint training split."""
    root = Path(root)
    data = generation_bundle._read(root / "mixed-training" / "inputs.json", 8192)
    require(sha(data) == INDEX, "untrusted clock index")
    pins = history._json(data)
    learn.mirror._prepare(test, set())
    plans = []
    seen = set()
    for i, (name, host) in enumerate(zip(history.TEST, test, strict=True)):
        device, clocks = _clock(root, name, pins[name], host, on_block=on_block)
        require(device not in seen, "duplicate clock device")
        seen.add(device)
        for j, ((first, _), costs) in enumerate(zip(host, clocks, strict=True)):
            plans.append((i, j, costs, _plans(model, first, costs)))

    return _summarize(plans, test)


def _summarize(plans, test):
    blocks = []
    hosts = [[] for _ in test]
    for i, j, costs, plan in plans:
        scores = _score(plan, test[i][j][1])
        hosts[i].append(scores)
        blocks.append(
            {
                "host": i,
                "block": j,
                "budget_ms": str(plan[0]),
                "costs_ms": list(map(str, costs)),
                "scores": scores,
            }
        )

    methods = tuple(blocks[0]["scores"])
    by_host = [
        {k: _mean([block[k] for block in host]) for k in methods} for host in hosts
    ]
    overall = {k: _mean([h[k] for h in by_host]) for k in methods}
    key = "excess_log_cost"
    blockers = [
        k
        for k in methods
        if k != "dream"
        and (
            overall["dream"][key] >= overall[k][key]
            or any(h["dream"][key] > h[k][key] for h in by_host)
        )
    ]
    return {
        "scope": "retrospective first-sweep elapsed wave budget",
        "excludes": "setup, compilation, unrecorded overhead and common reverse evaluation",
        "anchor_multiplier": MULTIPLIER,
        "random_permutations": len(PERMUTATIONS),
        "timeout": "charge remaining time, reveal no partial observation, stop",
        "blocks": blocks,
        "hosts": by_host,
        "overall": overall,
        "blockers": blockers,
        "equal_gpu_time_verified": False,
        "equal_billed_cost_verified": False,
        "new_gpu_runs": 0,
        "performance_evidence": False,
        **learn.DENY,
    }
