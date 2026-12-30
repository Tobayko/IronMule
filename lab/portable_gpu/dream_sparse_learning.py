"""Isolated decision analysis for the Q5_K expert screen.

Only the original 192 matched observations have outcomes. Each new decision
starts from a snapshot trained outside its prompt family. Nothing here can
authorize an executable, call a provider or change a performance threshold.
"""

import itertools
from dataclasses import dataclass
from statistics import mean, median

from ironmule._experience_store import encode, sha
from ironmule.trial_policy import Policy, Trial

from . import dream_dense_tournament as prior
from . import dream_sparse_study as study
from .dream_match import need
from .dream_sparse_verify import CASES

ARMS = tuple(range(1, 9))
FAMILIES = tuple(sorted({c[0] for c in CASES}))
BASES = ("fixed", "grid", "coordinate", "random", "cold")
MODELS = ("exploit", "information", "no_load")
METHODS = (*BASES, *MODELS)
SOURCES = {
    "programs350.json": "ba6df1213802be1b8d7724f19d36f0f0d1cddb145a3a79b76ce2cd93ad978b44",
    "series352.json": "232c4c27cde943bc43308f731faac35a4f1b2e05bb4508e4e40dddc179f86bb0",
    "attest352.json": "17d81f82c0333d67f0951e43ffc0d42ebb71ef0c22b2c334a69f64522ccc180d",
    "pre358.md": "ecf9d92a4bb44be0ffa6fec9a43e47dcb25d0158bc60dcb64fc4e10a719653d2",
}


@dataclass(frozen=True)
class Load:
    width: int
    histogram: tuple

    def __post_init__(self):
        need(
            type(self.width) is int
            and 1 <= self.width <= 320
            and type(self.histogram) is tuple
            and len(self.histogram) == 7
            and all(type(v) is int and v >= 0 for v in self.histogram)
            and 0 < sum(self.histogram) <= 256
            and 0 < self.rows <= self.width * 8,
            "invalid routed workload",
        )

    @property
    def rows(self):
        return sum(i * n for i, n in enumerate(self.histogram, 1))

    @property
    def unit_ns(self):
        return prior.prior.quantum(max(2, self.width)) // 4

    def features(self, arm, loaded=True):
        need(type(arm) is int and arm in ARMS and type(loaded) is bool, "bad choice")
        a, b, c = (1 if (arm - 1) & bit else -1 for bit in (4, 2, 1))
        factors = (1, a, b, c, a * b, a * c, b * c, a * b * c)
        if not loaded:
            return factors
        groups = sum(self.histogram)
        groups_of_four = groups + sum(self.histogram[4:])
        context = (
            1.0,
            1 - groups_of_four / self.rows,
            (groups - 32) / (groups + 32),
            (self.rows - 8 * self.width) / (8 * self.width),
        )
        return tuple(v * f for v in context for f in factors)


def responses(rows):
    contexts, table = {}, {}
    for entry in rows:
        i, j, arm = (entry[key] for key in ("case", "layer", "program"))
        need(
            all(type(v) is int for v in (i, j, arm))
            and 0 <= i < len(CASES)
            and 0 <= j < 4
            and arm in ARMS
            and (i, j, arm) not in table,
            "unexpected or repeated observation",
        )
        cell = i, j
        load = Load(entry["width"], tuple(entry["work"]["histogram"]))
        need(
            load.width == (sum(CASES[i]) if j < 3 else len(CASES[i]))
            and contexts.setdefault(cell, load) == load
            and len(entry["directions"]) == 2,
            "incomparable operands or missing order",
        )
        costs, savings = [], []
        for v in entry["directions"]:
            need(
                len(v["elapsed"]) == 3
                and all(type(ns) is int and ns > 0 for ns in v["elapsed"]),
                "incomplete measurement",
            )
            a, b, aa = v["elapsed"]
            saved = 1 - b / min(a, aa)
            need(
                saved == v["saved"] and v["won"] is (b < min(a, aa)),
                "wrong control comparison",
            )
            costs.append(a + b + aa)
            savings.append(saved)
        minimum = min(savings)
        table[i, j, arm] = Trial(median(savings), minimum, minimum > 0, sum(costs))
    need(len(table) == len(CASES) * 4 * len(ARMS), "incomplete observation set")
    return contexts, table


def verified(raw):
    need(all(sha(raw[k]) == v for k, v in SOURCES.items()), "foreign training inputs")
    programs = study.archive.load(raw, "programs350")["programs"]
    mapping = study.combinations_table(programs)
    need(
        all(1 + 4 * a + 2 * b + c == v for (a, b, c), v in mapping.items()),
        "factor order changed",
    )
    panel = study.score(raw)
    entries = panel.pop("observations")
    study.archive.same(panel, study.archive.load(raw, "attest352"))
    study.archive.same(entries, study.archive.load(raw, "series352"))
    return responses(entries)


def identity(cell, arm):
    return f"{cell[0]}/{cell[1]}/{arm}"


def train(contexts, table):
    """Training accepts only the caller's restricted, complete set of cells."""
    need(
        contexts and set(table) == {(*k, a) for k in contexts for a in ARMS},
        "training and labels differ",
    )
    fit = Policy(32)
    blind = Policy(8)
    values = {a: [] for a in ARMS}
    for (i, j, arm), v in sorted(table.items()):
        cell = i, j
        context = contexts[cell]
        for model, loaded in ((fit, True), (blind, False)):
            model.observe(
                identity(cell, arm), context.features(arm, loaded), v, context.unit_ns
            )
        values[arm].append(v)

    def score(arm):
        trials = values[arm]
        return (
            sum(t.success for t in trials),
            median(t.saving for t in trials),
            -sum(t.elapsed for t in trials),
            -arm,
        )

    return fit, blind, max(ARMS, key=score)


def run(method, limit, seed, cell, load, buy, order=()):
    """Consult only training, load, and each paid response in sequence."""
    need(method in METHODS and type(limit) is int and limit in (1, 3), "search cap")
    if method == "random":
        need(
            len(order) == len(set(order)) == limit
            and all(type(v) is int and v in ARMS for v in order),
            "invalid permutation prefix",
        )
    model = None
    if method == "cold":
        model = Policy(32)
    elif method in MODELS:
        model = seed[1 if method == "no_load" else 0].branch()
    features = {a: load.features(a, method != "no_load") for a in ARMS} if model else {}
    acquired = {}
    actions = []
    first = None
    cap = remaining = load.unit_ns * limit
    for step in range(1 if method == "fixed" else limit):
        available = [a for a in ARMS if a not in acquired]
        forecast = None
        if model:
            forecasts = {
                a: model.predict(
                    features[a], explore=method == "information" and step > 0
                )
                for a in available
            }
            arm = max(available, key=lambda a: (forecasts[a]["score"], -a))
            forecast = forecasts[arm]
        elif method == "fixed":
            arm = seed[2]
        elif method == "random":
            arm = order[step]
        elif method == "coordinate" and acquired:
            best = max(
                acquired,
                key=lambda a: (acquired[a].success, acquired[a].saving, -a),
            )
            arm = min(available, key=lambda a: (((a - 1) ^ (best - 1)).bit_count(), a))
        else:
            arm = available[0]
        need(
            type(arm) is int and arm in available and remaining > 0, "invalid purchase"
        )
        action = {"arm": arm, "forecast": forecast, "remaining": remaining}
        actions.append(action)
        value = buy(arm, remaining)
        if value is None:
            action["timeout"] = True
            remaining = 0
            break
        need(type(value) is Trial and value.elapsed <= remaining, "budget exceeded")
        remaining -= value.elapsed
        acquired[arm] = value
        action.update(
            elapsed=value.elapsed,
            saving=value.saving,
            worst=value.worst,
            success=value.success,
        )
        if model:
            action.update(
                error=value.saving - forecast["saving"],
                worst_error=value.worst - forecast["worst"],
                brier=(float(value.success) - forecast["probability"]) ** 2,
                cost_error=value.elapsed / load.unit_ns
                - forecast["expected_cost_fraction"],
                incoherent=forecast["worst"] > forecast["saving"],
            )
            model.observe(identity(cell, arm), features[arm], value, load.unit_ns)
        if first is None and value.success:
            first = [step + 1, cap - remaining]
        if not remaining:
            break
    return {
        "actions": actions,
        "first": first,
        "cap": cap,
        "spent": cap - remaining,
        "best": max([0.0, *(v.saving for v in acquired.values())]),
        "strict": max([0.0, *(v.reward for v in acquired.values())]),
    }


def evaluate(method, limit, seed, cell, load, labels, order=()):
    need(set(labels) == set(ARMS), "incomplete reference")

    def buy(arm, remaining):
        trial = labels[arm]
        return trial if trial.elapsed <= remaining else None

    path = run(method, limit, seed, cell, load, buy, order)
    oracle = max([0.0, *(v.saving for v in labels.values())])
    target = max(v.reward for v in labels.values())
    path.update(regret=oracle - path["best"], strict_regret=target - path["strict"])
    return path


def aggregate(paths):
    summary = prior.outcomes(paths)
    errors = [
        abs(a["cost_error"]) for p in paths for a in p["actions"] if "cost_error" in a
    ]
    return summary | {
        "cost_mae": mean(errors) if errors else None,
        "spent_ns": mean(p["spent"] for p in paths),
        "strict_reward": mean(p["strict"] for p in paths),
    }


def select(scores):
    names = ("fixed", *MODELS)
    return min(
        names,
        key=lambda name: (
            scores[name]["strict_regret"],
            -scores[name]["hit_rate"],
            scores[name]["censored_ns"],
            scores[name]["spent_ns"],
            names.index(name),
        ),
    )


def group(cell):
    return CASES[cell[0]][0]


def fit_fold(contexts, table, families):
    cells = {c: v for c, v in contexts.items() if group(c) in families}
    return train(cells, {k: v for k, v in table.items() if k[:2] in cells})


def locked_score(paths, include):
    scores = {
        method: aggregate(
            [
                entry
                for c in sorted(paths)
                if group(c) in include
                for entry in paths[c][method]
            ]
        )
        for method in (*METHODS, "meta")
    }

    def dominates(a, b):
        return (
            a["strict_regret"] < b["strict_regret"]
            and a["hit_rate"] >= b["hit_rate"]
            and a["censored_ns"] <= b["censored_ns"]
        )

    return {
        "stats": scores,
        "ahead": {k: dominates(scores["meta"], scores[k]) for k in BASES},
    }


def compare(contexts, table):
    """Nested validation. Never lend training outcomes across an outer boundary."""
    need(
        set(contexts) == set(itertools.product(range(len(CASES)), range(4)))
        and set(table) == {(*k, a) for k in contexts for a in ARMS},
        "missing cells",
    )
    cells = sorted(contexts)
    trained = {}
    states = {}

    def fold(families):
        if families not in trained:
            seed = fit_fold(contexts, table, families)
            trained[families] = seed
            states["+".join(map(str, families))] = {
                "loaded": seed[0].state(),
                "no_load": seed[1].state(),
                "fixed": seed[2],
            }
        return trained[families]

    def replay(method, limit, families, cell, permutation=()):
        need(group(cell) not in families, "validation leak")
        seed = fold(families) if method in ("fixed", *MODELS) else None
        return evaluate(
            method,
            limit,
            seed,
            cell,
            contexts[cell],
            {a: table[(*cell, a)] for a in ARMS},
            permutation,
        )

    summary, recordings = {}, {}
    for limit in (1, 3):
        selections = {}
        traces = {}
        curve = {str(n): [] for n in range(4)}
        for hold in FAMILIES:
            train_on = tuple(f for f in FAMILIES if f != hold)
            inner = {}
            for method in ("fixed", *MODELS):
                inner[method] = aggregate(
                    [
                        replay(
                            method,
                            limit,
                            tuple(f for f in train_on if f != group(c)),
                            c,
                        )
                        for c in cells
                        if group(c) != hold
                    ]
                )
            selected = select(inner)
            selections[str(hold)] = {
                "training": train_on,
                "validation": inner,
                "chosen": selected,
            }
            for c in cells:
                if group(c) != hold:
                    continue
                panel = {}
                for method in METHODS:
                    orders = (
                        itertools.permutations(ARMS, limit)
                        if method == "random"
                        else [()]
                    )
                    panel[method] = [
                        replay(method, limit, train_on, c, order) for order in orders
                    ]
                panel["meta"] = panel[selected]
                traces[c] = panel
                curve["0"].extend(panel["cold"])
                for size in (1, 2):
                    curve[str(size)].extend(
                        replay("exploit", limit, subset, c)
                        for subset in itertools.combinations(train_on, size)
                    )
                curve["3"].extend(panel["exploit"])

        pooled = locked_score(traces, FAMILIES)
        omissions = {
            str(f): locked_score(traces, [a for a in FAMILIES if a != f])
            for f in FAMILIES
        }
        passed = all(all(v["ahead"].values()) for v in (pooled, *omissions.values()))
        summary[str(limit)] = {
            "proposal_cap": limit,
            "outer_selection": selections,
            "pooled": pooled,
            "omissions": omissions,
            "by_family": {str(f): locked_score(traces, [f]) for f in FAMILIES},
            "exploitation_curve": {k: aggregate(paths) for k, paths in curve.items()},
            "strict_advantage": passed,
        }
        recordings[str(limit)] = [
            {"case": i, "layer": j, "held": group((i, j)), "methods": traces[i, j]}
            for i, j in cells
        ]

    report = {
        "scope": "retrospective_exact_cpu_expert_operations",
        "families": list(FAMILIES),
        "trials": len(table),
        "measured_ns": sum(t.elapsed for t in table.values()),
        "studies": summary,
        "state_sha": sha(encode(states)),
        "paths_sha": sha(encode(recordings)),
        "decision": "seek_new_panel"
        if all(s["strict_advantage"] for s in summary.values())
        else "reject_and_pause",
        "usd": 0,
        "hardware_limit": False,
        "cause_confirmed": False,
        "adopt": False,
        "g2": False,
    }
    return report, states, recordings
