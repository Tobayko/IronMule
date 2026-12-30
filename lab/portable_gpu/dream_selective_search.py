"""Equal two-probe replay on fresh seed groups. No test-set retraining."""

from itertools import permutations
from statistics import fmean

from . import dream_selective as trial

need = trial.need
METHODS = ("dream", "grid", "coordinate", "random")
SECONDS = (8, 12, 16, 24, 40, 80, 160)


def rank(group, arm):
    rows = [r["outcomes"][arm] for r in group]
    violations = {k for r in rows for k in r["losses"]}
    return (
        int(bool(violations)),
        int(bool(violations & {"accuracy", "oracle"})),
        max(
            max(r["ratios"][k] for k in trial.native.grade.clocks.METRICS) for r in rows
        ),
    )


def paths(order, observe):
    """The coordinate tuner sees only its purchased first neighbor."""

    def follow(first, other):
        score = observe(first)
        return first + ("B" if score[1] == 0 and score[2] < 1 else other)

    return {
        "dream": ["".join(order[:2])],
        "grid": ["SL", "LS"],
        "coordinate": [follow("S", "L"), follow("L", "S")],
        "random": ["".join(p) for p in permutations(trial.POLICY, 2)],
    }


def account(path, costs, quality):
    need(
        len(path) == len(set(path)) == 2 and set(path) <= trial.POLICY.keys(),
        "probe path",
    )
    total = costs["A"] + costs["X"]
    best = min(quality.values())
    elapsed = []
    for arm in path:
        total += costs[arm]
        elapsed.append(total)
    return {
        "path": path,
        "measured_ns": total,
        "first_best": int(quality[path[0]] == best),
        "first_pass": int(not quality[path[0]][0]),
        "any_pass": int(any(not quality[a][0] for a in path)),
        "best_seen": int(any(quality[a] == best for a in path)),
        "by_deadline": [
            int(
                any(
                    t <= limit * 10**9 and quality[a] == best
                    for a, t in zip(path, elapsed, strict=True)
                )
            )
            for limit in SECONDS
        ],
    }


def compare(plan, cells):
    need(
        [(r["seed"], r["lead"], r["order"]) for r in cells] == list(trial.schedule()),
        "coverage",
    )
    need(
        plan["probes"] == 2
        and plan["slot_ns"] == trial.LIMIT_NS
        and set(plan["rank"]) == trial.POLICY.keys()
        and len(plan["rank"]) == 3,
        "budget",
    )
    evidence = []
    for seed in trial.SEEDS:
        group = [r for r in cells if r["seed"] == seed]
        times = {
            a: [r["arms"][a]["clock"]["elapsed"] for r in group] for a in trial.ARMS
        }
        need(
            all(
                len(v) == 4
                and all(type(t) is int and 0 < t <= trial.LIMIT_NS for t in v)
                for v in times.values()
            ),
            "slot cost",
        )
        costs = {k: sum(v) for k, v in times.items()}
        scores = {a: rank(group, a) for a in trial.POLICY}
        orders = paths(plan["rank"], scores.__getitem__)
        reports = {
            k: [account(path, costs, scores) for path in p] for k, p in orders.items()
        }
        evidence.append(
            {
                "seed": seed,
                "scores": {k: list(v) for k, v in scores.items()},
                "costs": costs,
                "methods": reports,
            }
        )
    summary = {}
    for name in METHODS:
        groups = [row["methods"][name] for row in evidence]
        summary[name] = {
            key: fmean(fmean(v[key] for v in paths) for paths in groups)
            for key in (
                "first_best",
                "first_pass",
                "any_pass",
                "best_seen",
                "measured_ns",
            )
        }
        summary[name]["by_deadline"] = [
            fmean(fmean(v["by_deadline"][i] for v in paths) for paths in groups)
            for i in range(len(SECONDS))
        ]
        need(
            summary[name]["by_deadline"][-1] == summary[name]["best_seen"],
            "elapsed time",
        )
    return {
        "per_seed": evidence,
        "summary": summary,
        "probes": 2,
        "measured_slots": 16,
        "reserved_seconds": 160,
        "deadlines_s": list(SECONDS),
        "training_included": False,
        "devices_held_out": 0,
        **trial.DENY,
    }
