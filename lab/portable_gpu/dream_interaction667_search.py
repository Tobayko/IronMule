"""Fixed versus adaptive inspection of a three-factor SM86 panel.

The chooser sees only an intent and the numerical observations it has
already acquired. A separate replay prices and validates each response.
Every random ordering is equally weighted, including early stops.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations

from ironmule import trial_cube as cube
from ironmule.trial_history import digest, integer
from ironmule.trial_window import Window

from . import dream_interaction667_panel as plan
from .dream_match import need

LEARNERS = ("mean", "additive", "2", "4", "6")
RULES = LEARNERS + ("fixed", "grid", "local", "declared")
BUDGETS = {
    "slots": Window(5, plan.data.CAP, 10_000_000_000),
    "time": Window(5, plan.data.CAP, 4_000_000_000),
}


def menu(order):
    need(
        type(order) is tuple
        and all(type(i) is int for i in order)
        and sorted(order) == list(range(8)),
        "bad order",
    )
    return (0,) + tuple(i for i in order if i)


@dataclass(frozen=True, slots=True)
class Decision:
    identity: str
    declared: tuple
    fixed: int

    def __post_init__(self):
        need(
            digest(self.identity) and integer(self.fixed, 1, 7), "invalid configuration"
        )
        menu(self.declared)

    def choose(self, method, acquired, model=None):
        need(
            method in RULES and type(acquired) is tuple and len(acquired) < 5,
            "unsupported policy",
        )
        ids = tuple(i for i, _ in acquired)
        n = len(ids)
        need(
            len(set(ids)) == n
            and all(integer(i, 0, 7) for i in ids)
            and (not n or ids[0] == 0),
            "invalid query",
        )
        if not n:
            return 0
        if method == "grid":
            return n
        if method == "declared":
            return menu(self.declared)[n]
        if method == "fixed":
            return self.fixed if n == 1 else None
        if method == "local":
            best = min(plan.score(y, i) for i, y in acquired)[-1]
            return min(
                (j for j in range(8) if j not in ids),
                key=lambda j: ((best ^ j).bit_count(), j),
            )
        need(
            ids == cube.OBSERVED[:n] and type(model) is cube.Response,
            "invalid acquisition",
        )
        if n < 4:
            return cube.OBSERVED[n]
        ys = model.predict(self.identity, plan.DOMAIN, cube.Fractional(acquired))
        return min(plan.score(y, i) for i, y in zip(cube.TARGETS, ys, strict=True))[-1]


@dataclass(frozen=True, slots=True)
class Observation:
    values: tuple
    image: str
    ns: int
    passed: bool

    def __post_init__(self):
        need(
            type(self.values) is tuple
            and len(self.values) == 8
            and all(integer(v, 0, 4096) for v in self.values)
            and min(self.values[:5]) > 0
            and digest(self.image)
            and integer(self.ns, 1, plan.data.CAP)
            and type(self.passed) is bool,
            "invalid observation",
        )


def play(window, buy, ask):
    need(
        type(window) is Window
        and window in BUDGETS.values()
        and callable(buy)
        and callable(ask),
        "invalid replay",
    )
    cells = []
    images = {}
    elapsed = 0
    trace = []
    hit = None
    stop = "budget"
    while window.open(elapsed, len(cells)):
        i = ask(tuple(cells))
        if i is None:
            need(len(cells) == 2, "premature pause")
            stop = "fixed"
            break
        need(
            integer(i, 0, 7) and i not in dict(cells) and (cells or i == 0),
            "repeated or skipped query",
        )
        response = buy(i)
        need(
            type(response) is Observation and response.ns <= window.cap_ns,
            "invalid inspection",
        )
        duplicate = images.get(response.image)
        if duplicate is None:
            images[response.image] = response
            elapsed += response.ns
        else:
            need(
                duplicate.ns == response.ns and duplicate.values == response.values,
                "different alias",
            )
        cells.append((i, response.values))
        trace.append((i, elapsed, duplicate is None))
        if response.passed and duplicate is None:
            hit = i
            stop = "hit"
            break
    need(trace and elapsed <= window.allowance_ns, "invalid spending")
    return {
        "stop": stop,
        "attempts": len(cells),
        "distinct": len(images),
        "path": tuple(trace),
        "hit": hit,
        "ns": elapsed,
    }


def tally(replays, pool, build):
    need(
        bool(replays)
        and type(pool) is tuple
        and len(set(pool)) == len(pool)
        and all(integer(i, 0, 7) for i in pool)
        and integer(build, 1, plan.data.FIXED),
        "invalid cost or judgment",
    )
    sums = {
        "hits": 0,
        "probes": 0,
        "inspections": 0,
        "inspect_ns": 0,
        "total_ns": 0,
        "position_sum": 0,
        "first_ns_sum": 0,
        "area": 0,
        "regret": 0,
    }
    prefix = [0] * 5
    ranks = [0] * 9
    for row in replays:
        k = row["hit"]
        found = k is not None
        cost = build + row["ns"]
        n = row["attempts"]
        sums["probes"] += n
        sums["inspections"] += row["distinct"]
        sums["inspect_ns"] += row["ns"]
        sums["total_ns"] += cost
        if found:
            need(k in pool and row["path"][-1][0] == k, "foreign hit")
            sums["hits"] += 1
            sums["position_sum"] += n
            sums["first_ns_sum"] += cost
            sums["area"] += 6 - n
            for i in range(n - 1, 5):
                prefix[i] += 1
        rank = pool.index(k) if found else len(pool)
        ranks[rank] += 1
        sums["regret"] += rank
    count = len(replays)
    hits = sums["hits"]
    return dict(
        count=count,
        work=sums,
        rank_counts=tuple(ranks),
        prefix=tuple(Fraction(v, count) for v in prefix),
        **{k: Fraction(v, count) for k, v in sums.items()},
        first_position=Fraction(sums["position_sum"], hits) if hits else None,
        first_ns=Fraction(sums["first_ns_sum"], hits) if hits else None,
        cost_per_hit=Fraction(sums["total_ns"], hits) if hits else None,
    )


def compare(rows):
    full = rows["6"]
    others = [row for key, row in rows.items() if key != "6"]
    no_worse = all(
        full["hits"] >= row["hits"]
        and full["area"] >= row["area"]
        and full["regret"] <= row["regret"]
        and all(a >= b for a, b in zip(full["prefix"], row["prefix"], strict=True))
        for row in others
    )
    return {
        "no_worse": no_worse,
        "strict_hit": any(full["hits"] > r["hits"] for r in others),
    }


def race(window, decision, models, observations, pool, build):
    need(
        type(decision) is Decision
        and tuple(models) == LEARNERS
        and type(observations) is tuple
        and len(observations) == 8
        and all(type(r) is Observation for r in observations)
        and {i for i, r in enumerate(observations) if r.passed} == set(pool),
        "invalid panel",
    )
    buy = observations.__getitem__
    paths = {}
    rows = {}
    for method in RULES:

        def choose(acquired, name=method):
            return decision.choose(name, acquired, models.get(name))

        row = play(window, buy, choose)
        paths[method] = row
        rows[method] = tally([row], pool, build)
    uniform = []
    for perm in permutations(range(1, 8), 4):
        order = (0, *perm)
        uniform.append(play(window, buy, lambda observed, o=order: o[len(observed)]))
    rows["uniform"] = tally(uniform, pool, build)
    need(rows["uniform"]["count"] == 840, "missing random permutations")
    return {"paths": paths, "metrics": rows, "comparison": compare(rows)}


def forecast(unit, models, omissions):
    need(tuple(models) == LEARNERS and len(omissions) == 6, "missing forecasts")
    partial = unit.acquired()

    def predict(model):
        return model.predict(unit.identity, plan.DOMAIN, partial)

    estimates = {k: predict(model) for k, model in models.items()}
    leave = tuple(predict(model) for model in omissions)
    intervals = tuple(
        tuple((min(column), max(column)) for column in zip(*points, strict=True))
        for points in zip(*leave, strict=True)
    )
    losses = {k: cube.residuals(unit, p, plan.SCALES) for k, p in estimates.items()}
    better = all(
        losses["6"][measure] < losses[k][measure]
        for k in LEARNERS
        if k != "6"
        for measure in ("mae", "mse")
    )
    predicted = {
        k: min(plan.score(y, i) for i, y in zip(cube.TARGETS, p, strict=True))[-1]
        for k, p in estimates.items()
    }
    truth = min(plan.score(unit.rows[i], i) for i in cube.TARGETS)[-1]
    return {
        "predictions": estimates,
        "losses": losses,
        "strict": better,
        "ranges": intervals,
        "omissions": leave,
        "effects": unit.effects(),
        "choices": predicted,
        "hindsight": truth,
    }


def combine(results):
    need(tuple(results) == tuple(plan.TARGETS), "incomplete transfer test")
    sessions = tuple(results.values())
    trained = all(x["forecast"]["strict"] for x in sessions)
    decision = all(
        all(c["no_worse"] for c in comparisons)
        and any(c["strict_hit"] for c in comparisons)
        for comparisons in (
            [x["races"][b]["comparison"] for b in BUDGETS] for x in sessions
        )
    )
    independent = all(s["aliases"] == 0 for s in sessions)
    policy = (
        "independent_replication_only"
        if trained and decision and independent
        else "pause"
    )
    totals = {}
    for b in BUDGETS:
        totals[b] = {}
        for name in (*RULES, "uniform"):
            rows = [s["races"][b]["metrics"][name] for s in sessions]
            v = {k: sum(r[k] for r in rows) for k in rows[0]["work"]}
            totals[b][name] = dict(
                **v,
                cost_per_hit=v["total_ns"] / v["hits"] if v["hits"] else None,
                first_ns=v["first_ns_sum"] / v["hits"] if v["hits"] else None,
                first_position=v["position_sum"] / v["hits"] if v["hits"] else None,
            )
    return dict(
        totals=totals,
        forecast=trained,
        decision=decision,
        distinct=independent,
        next=policy,
        **plan.STATUS,
    )
