"""Cost-matched retrospective search for companion stability, never speed."""

from itertools import permutations

from . import dream_prefill_audit as audit
from .dream_match import need

FILL = (0, 3, 5, 6, 1, 2, 4)
POLICIES = ("first_difference", "grid", "coordinate")
PINS = {
    "search.md": "34a51c4c92d2074145621b53b99e92569ef42049f0f5b049c156d490498972f4",
    "clarification.md": "3809ae7cad046702009c666dbdd68adc0357d6f6a2097f96ddacb9799b0184a8",
}


def fit(training):
    if not 0 < training["changed"] < training["positions"]:
        return []
    loss = training["errors"]
    return sorted(int(t) for t, v in loss.items() if v == min(loss.values()))


def transfer(tests):
    panels = {
        (s, k): audit.combine([tests[s, k, "joint", 7]])
        for s in audit.SEEDS
        for k in ("copy2", "tail2")
    }
    train = (audit.SEEDS[0], "copy2")
    boundaries = fit(panels[train])
    return {
        "training_key": list(train),
        "training": panels[train],
        "optima": boundaries,
        "unique": len(boundaries) == 1,
        "checks": [
            {
                "key": list(key),
                "panel": v,
                "sensitivity_tested": v["changed"] > 0,
                "error_range": [
                    f(v["errors"][str(t)] for t in boundaries) for f in (min, max)
                ]
                if boundaries
                else None,
            }
            for key, v in panels.items()
            if key != train
        ],
    }


def order(training):
    need(set(training) == set(range(8)), "incomplete training")
    return sorted(
        range(7),
        key=lambda k: (
            not training[k]["stable"],
            -k.bit_count(),
            training[k]["loss"],
            -k,
        ),
    )


def consult(method, read, explicit=()):
    """Only read the chosen cells. The scoring oracle is outside this function."""
    need(method in (*POLICIES, "random", "transfer"), "policy")
    seen = {}
    parent = 7
    mask = 7
    for i in range(4):
        if i:
            if method == "grid":
                mask = (7, 0, 3, 5)[i]
            elif method == "coordinate":
                mask = parent & ~(1 << (i - 1))
            elif method == "first_difference":
                first = seen[mask]["first"]
                if first is not None:
                    mask &= ~(1 << first[0])
            else:
                mask = explicit[i - 1]
            if mask in seen:
                mask = next(m for m in FILL if m not in seen)
        need(mask in range(8) and mask not in seen, "bad search query")
        seen[mask] = read(mask)
        if (seen[mask]["loss"], -mask) < (seen[parent]["loss"], -parent):
            parent = mask
    return list(seen)


def score(path, best):
    need(len(path) == len(set(path)) == 4 and path[0] == 7, "budget")
    first = next((i + 1 for i, m in enumerate(path) if m in best), None)
    return {"order": path, "first_hit": first, "success": first is not None}


def compare(cells, previous=None):
    need(set(cells) == set(range(8)), "incomplete search")
    paths = {k: consult(k, cells.__getitem__) for k in POLICIES}
    if previous is not None:
        paths["transfer"] = consult("transfer", cells.__getitem__, order(previous))
    random = [
        consult("random", cells.__getitem__, seq) for seq in permutations(range(7), 3)
    ]
    stable = [k for k in range(8) if cells[k]["stable"]]
    best = [k for k in stable if k.bit_count() == max(m.bit_count() for m in stable)]
    trials = [score(path, best) for path in random]
    return {
        "stable": stable,
        "best": best,
        "identifiable": bool(best),
        "methods": {k: score(path, best) for k, path in paths.items()},
        "random": {
            "orders": len(trials),
            "successful": sum(r["success"] for r in trials),
            "first_hit": [
                sum(r["first_hit"] == i for r in trials) for i in range(1, 5)
            ],
        },
    }


def benchmark(tests):
    a, b = [{i: tests[s, "copy2", "joint", i] for i in range(8)} for s in audit.SEEDS]
    return {
        "budget_per_method": 4,
        "objective": "fewest_disabled_blocks_with_all_first_stream_probes_invariant",
        "matched_paid_time": False,
        "cold": compare(a),
        "held_panel": compare(b, a),
        "count_model": transfer(tests),
        "deployment": False,
        "timing": False,
    }
