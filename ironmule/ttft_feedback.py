"""Calibrate direct probes against subsequent paired HTTP trials, for search only."""
from __future__ import annotations

import math
from itertools import permutations
from statistics import fmean, median

from . import mixed_policy, ttft_credit
from ._experience_store import DIGEST, encode, sha

LIVE_CREDIT = ttft_credit.VERSION
VERSION = "paired-width-v1"
PANELS = "paired-panels-v1"
CAPACITY = ("output_tps", "per_user_tps", "requests_per_s")
LIVE_WIDTHS = (2, 4)
LIVE_CAPACITY = (*CAPACITY, *(f"copy{w}.output_tps" for w in LIVE_WIDTHS))
WIDTHS = (2, 4, 8, 16)
METRICS = ("ttft_p50_ms", "ttft_p95_ms", "output_tps")
SIZE = len(WIDTHS)*len(METRICS)
WINDOW = 24
PRIOR = 4
LIMIT = math.log(1.20)


def enabled(scope):
    runtime = scope.get("runtime")
    return isinstance(runtime, dict) and runtime.get("ttft_feedback") == VERSION


def _costs(sample):
    """Lower is better. Project 108 additional decode steps after 12 measured tokens."""
    values = []
    for i in range(0, 8, 2):
        if "first_ms" in sample:
            pair = sorted(sample["first_ms"][i]+sample["first_ms"][i+1])
            values.extend((median(pair), pair[math.ceil(.95*len(pair))-1]))
        else:
            # Historical reports have only wave summaries, never impute pooled arrivals.
            values.extend(fmean(sample[k][i:i+2]) for k in ("prefill", "p95"))
        values.append(fmean(sample["elapsed"][j]+108*sample["decode"][j] for j in (i, i+1)))
    return values


def predict(samples, controls):
    """Pessimistic per-width log gains across repeats and reference workers."""
    own, refs = [list(map(_costs, rows)) for rows in (samples, controls)]
    return [round(math.log(min(base)/max(trial)), 9)
            for base, trial in zip(zip(*refs, strict=True), zip(*own, strict=True), strict=True)]


def observation(screen, plan, confirmation, comparisons):
    """One training example per completed trial. Keep both HTTP orders for replay."""
    controls = [r["sample"] for r in screen["rows"] if r["plan"] == screen["baseline"]]
    nominees = [r["sample"] for r in screen["rows"] if r["plan"] == plan]
    if len(controls) != 2 or len(nominees) != 2 or len(comparisons) != 2:
        raise ValueError("incomplete paired latency feedback")
    orders = []
    for order in comparisons:
        values = []
        for width in WIDTHS:
            for metric in METRICS:
                row = order["performance"][str(width)][metric]
                gain = math.log(row["candidate"]/row["stronger_control"])
                values.append(round(gain if metric == "output_tps" else -gain, 9))
        orders.append(values)
    result = {"context": screen["feedback"]["context"], "probe": predict(nominees, controls),
              "specialized": predict([confirmation], controls), "orders": orders}
    if "panels" in screen["feedback"]:
        # Unlike the direct probe, HTTP includes queuing and staggered arrivals.
        # Both mixed medians and mixed tails remain separate from copy waves.
        mixed = []
        for order in comparisons:
            quality = order["quality"]
            mixed.append([round(math.log(min(quality[a][k] for a in ("A", "AA")) / quality["B"][k]), 9)
                          for k in METRICS[:2]])
        result["panels"] = {"scope": screen["feedback"]["panels"]["scope"], "burst": plan["burst"],
                            "mixed": mixed, "direct": _latency_predict(nominees, controls)}
        if screen.get("wave", {}).get("lead") == mixed_policy.SPLIT:
            # Compare every throughput measure to its own stronger HTTP
            # control. Staggered probe durations cannot see the FIFO scan.
            result["panels"]["capacity"] = [
                [round(math.log(q["B"][key] / max(q["A"][key], q["AA"][key])), 9) for key in CAPACITY]
                for q in (order["quality"] for order in comparisons)
            ]
        if "profile_live" in screen:
            # The live screen has no split layout. Retain all control values so
            # that drift and an order effect can veto a proposed attribution.
            trials = [{"order": order["order"],
                       "rates": [[order["quality"][arm][metric] for arm in ("A", "B", "AA")]
                                 for metric in CAPACITY] + [
                           [order["performance"][str(w)]["output_tps"][arm] for arm in ("A", "candidate", "AA")]
                           for w in LIVE_WIDTHS]} for order in comparisons]
            result["live_capacity"] = {"review": sha(encode(screen["profile_live"])),
                                       "plan": dict(plan), "orders": trials}
            _live_row(result, screen, sha(encode(plan)))
    return result


def _vector(values):
    if (type(values) is not list or len(values) != SIZE
            or any(type(v) not in (float, int) or not math.isfinite(v) for v in values)):
        raise ValueError("invalid latency feedback vector")
    return values


def errors(example):
    """An optimistic probe overestimates the gain against at least one HTTP control."""
    orders = example["orders"]
    if type(orders) is not list or len(orders) != 2:
        raise ValueError("missing HTTP feedback order")
    _vector(example["specialized"])
    return [p-min(a, b) for p, a, b in zip(_vector(example["probe"]), *map(_vector, orders), strict=True)]


def binding(parent, champion, protocol, header):
    """Bind paired feedback to one parent, frozen worker, search and generated kernel."""
    return sha(encode([VERSION, parent, champion, protocol, header]))


def fit(screen, parent, history, *, panels=False):
    """Fit bounded one-sided residuals. No imported rows or older branch can lower a gate."""
    if type(parent) is not str or not DIGEST.fullmatch(parent) or type(history) is not list:
        raise ValueError("missing local latency history")
    if not history or history[-1].get("active") != parent:
        raise ValueError("latency history must end at the active decision")
    header = screen.get("layout", {}).get("sha256")
    if header is not None and screen["layout"]["parent"] != parent:
        raise ValueError("layout and latency parents disagree")
    context = binding(parent, screen["champion"], screen["protocol"], header)
    rows, seen = [], set()
    for row in reversed(history):
        if row["status"] in ("passed", "revoked") or row["champion"] != parent:
            break
        example = row.get("feedback")
        if row["status"] != "veto" or example is None or example["context"] != context:
            continue
        strategy = row["strategy"]
        if type(strategy) is not str or not DIGEST.fullmatch(strategy) or strategy in seen:
            raise ValueError("invalid or repeated latency feedback")
        seen.add(strategy)
        rows.append(errors(example))
        if len(rows) == WINDOW:
            break
    # Ridge intercept per cell with four zero-error priors. Clip each contribution
    # before fitting. A pessimistic forecast cannot earn an artificial bonus.
    correction = [round(max(0., math.fsum(max(-LIMIT, min(LIMIT, r[i])) for r in rows)/(PRIOR+len(rows))), 9)
                  for i in range(SIZE)]
    model = {"parent": parent, "context": context, "trials": len(rows), "correction": correction}
    if panels:
        model["panels"] = _panel_fit(screen, parent, history)
    model["history_sha256"] = sha(encode(history))
    return model


def _latency_predict(samples, controls):
    """Median and p95 of each paired width, followed by the two mixed probe waves."""
    def latencies(sample):
        result = []
        for i in range(0, 10, 2):
            values = sorted(sample["first_ms"][i] + sample["first_ms"][i+1])
            result.extend((median(values), values[math.ceil(.95 * len(values))-1]))
        return result

    own, refs = [list(map(latencies, rows)) for rows in (samples, controls)]
    return [round(math.log(min(base)/max(trial)), 9)
            for base, trial in zip(zip(*refs, strict=True), zip(*own, strict=True), strict=True)]


def _live_row(feedback, screen, strategy):
    """Match the exact specialization kept by the independent generation replay."""
    from . import evolution

    data = feedback.get("live_capacity")
    if (type(data) is not dict or set(data) != {"review", "plan", "orders"}
            or data["review"] != sha(encode(screen["profile_live"]))
            or sha(encode(data["plan"])) != strategy or feedback["panels"]["burst"] != 1):
        raise ValueError("unbound live capacity observation")
    plan = data["plan"]
    evolution.validate(plan)
    if ("layout" in plan or plan.get("burst") != 1 or plan["stripe"] not in (8, 32)
            or any(plan[k] for k in ("tile", "triple", "ordered", "gather"))):
        raise ValueError("unexpected live capacity plan")
    orders = data["orders"]
    if type(orders) is not list or len(orders) != 2:
        raise ValueError("incomplete live capacity orders")
    for item, label in zip(orders, ("A,B,AA", "B,A,AA"), strict=True):
        if (type(item) is not dict or set(item) != {"order", "rates"} or item["order"] != label
                or type(item["rates"]) is not list or len(item["rates"]) != len(LIVE_CAPACITY)
                or any(type(triple) is not list or len(triple) != 3 or any(
                    type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in triple)
                    for triple in item["rates"])):
            raise ValueError("invalid live capacity orders")
    return plan, [item["rates"] for item in orders]


def _live_warnings(rows):
    """A search hint from one-factor contrasts. No positive credit or causality claim."""
    warnings = []
    for (plan, trial), (peer, reference) in permutations(rows, 2):
        changed = [key for key in plan if plan[key] != peer[key]]
        if changed not in (["stripe"], ["packed"]):
            continue
        margins = []
        for j in range(len(LIVE_CAPACITY)):
            values = []
            for own, other in zip(trial, reference, strict=True):
                a, b, aa = own[j]
                u, v, uu = other[j]
                # Lose in absolute terms, to both G1 controls, and even with
                # our weaker control against the peer's stronger control.
                best = math.log(b) - math.log(min(a, aa))
                worst_peer = math.log(v) - math.log(max(u, uu))
                values.append(min(math.log(v) - math.log(b), -best, worst_peer - best))
            margins.append(min(values))
        # One bounded warning, even when requests/s and tokens/s share the loss.
        risk = round(min(LIMIT, max(margins)) / (PRIOR + 1), 9)
        if risk > 0:
            warnings.append({"plan": plan, "peer": sha(encode(peer)), "axis": changed[0],
                             "metric": LIVE_CAPACITY[margins.index(max(margins))], "risk": risk})
    return warnings


def _live_penalty(warnings, plan):
    # The exact plans are already excluded. Transfer one warning to the
    # alternate corner only, keeping every non-experimental field fixed.
    if type(plan) is not dict:
        raise ValueError("missing live ranking plan")
    risks = []
    for row in warnings:
        axis, old = row["axis"], row["plan"]
        other = "packed" if axis == "stripe" else "stripe"
        if other in plan and plan[other] != old[other] and encode({**old, other: plan[other]}) == encode(plan):
            risks.append(row["risk"])
    return max(risks, default=0.)


def _panel_fit(screen, parent, history):
    """Carry adverse evidence across header edits only for the same local parent and burst mode."""
    scope = sha(encode([PANELS, parent, screen["champion"], screen["protocol"]]))
    counts = [0, 0]
    seen = set()
    sums = [[0.] * 10 for _ in counts]
    split = screen.get("wave", {}).get("lead") == mixed_policy.SPLIT
    losses = [0., 0.]
    live = []
    fields = {"scope", "burst", "mixed", "direct"}
    for row in reversed(history):
        if row["status"] in ("passed", "revoked") or row["champion"] != parent or row["active"] != parent:
            break
        feedback = row.get("feedback")
        if row["status"] != "veto" or feedback is None:
            continue
        extra = feedback.get("panels")
        if (not isinstance(extra, dict) or set(extra) - {"capacity"} != fields
                or type(extra["scope"]) is not str or not DIGEST.fullmatch(extra["scope"])):
            raise ValueError("missing panel observations")
        if extra.get("scope") != scope:
            continue
        strategy = row["strategy"]
        if type(strategy) is not str or not DIGEST.fullmatch(strategy) or strategy in seen:
            raise ValueError("invalid or repeated panel strategy")
        seen.add(strategy)
        errors(feedback)
        mode, mixed, direct = extra["burst"], extra["mixed"], extra["direct"]
        if (type(mode) is not int or mode not in (0, 1) or type(mixed) is not list or len(mixed) != 2
                or any(type(x) is not list or len(x) != 2 for x in mixed)
                or type(direct) is not list or len(direct) != 10
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in direct + mixed[0] + mixed[1])):
            raise ValueError("invalid panel evidence")
        if split != ("capacity" in extra):
            raise ValueError("mixed capacity evidence differs from local protocol")
        if split:
            capacity = extra["capacity"]
            if (type(capacity) is not list or len(capacity) != 2
                    or any(type(row) is not list or len(row) != len(CAPACITY) for row in capacity)
                    or any(type(v) not in (int, float) or not math.isfinite(v) for row in capacity for v in row)):
                raise ValueError("invalid mixed capacity observations")
            # At most one bounded loss per trial. Require the same metric
            # to lose in both orders. Faster probes cannot erase it.
            losses[mode] += min(LIMIT, max(0., *(-max(pair) for pair in zip(*capacity, strict=True))))
        if "profile_live" in screen:
            if feedback["context"] != binding(parent, screen["champion"], screen["protocol"], None):
                raise ValueError("unbound live capacity context")
            live.append(_live_row(feedback, screen, strategy))
        counts[mode] += 1
        orders = [[x for j, x in enumerate(vector) if j % 3 != 2] + values
                  for vector, values in zip(feedback["orders"], mixed, strict=True)]
        for i, (a, b) in enumerate(zip(*orders, strict=True)):
            # Require both counter-orders to regress in this cell. A change of
            # kernel must never erase the local warning or earn a speed bonus.
            if max(a, b) < -math.log(1.01):
                sums[mode][i] += min(LIMIT, max(0., direct[i] - max(a, b)))
        if len(seen) == WINDOW:
            break
    model = {"scope": scope, "counts": counts, "correction": [
        [round(x/(PRIOR+n), 9) for x in row] for row, n in zip(sums, counts, strict=True)]}
    if split:
        model["capacity_loss"] = [round(total/(PRIOR+n), 9) for total, n in zip(losses, counts, strict=True)]
    warnings = _live_warnings(live)
    if "live_credit" in screen:
        if screen["live_credit"] != LIVE_CREDIT or "profile_live" not in screen:
            raise ValueError("unbound drift review")
        warnings, model["live_credit"] = ttft_credit.review(live, warnings, LIVE_CAPACITY)
    if warnings:
        model["live_warnings"] = warnings
    return model


def penalty(model, samples, controls, *, burst=None, plan=None):
    if not model:
        return 0.
    panels = model.get("panels")
    caution = capacity_risk = 0.
    if panels:
        if type(burst) is not int or burst not in (0, 1):
            raise ValueError("missing admission mode")
        if panels["counts"][burst]:
            margins = _latency_predict(samples, controls)
            caution = max(max(0., correction - max(0., gain)) for correction, gain in
                          zip(panels["correction"][burst], margins, strict=True))
        if "capacity_loss" in panels:
            caution += panels["capacity_loss"][burst]
        if "live_warnings" in panels and burst:
            # A common latency residual must not mask this distinct capacity warning.
            capacity_risk = _live_penalty(panels["live_warnings"], plan)
    if not model["trials"]:
        return caution + capacity_risk
    gains = predict(samples, controls)
    shortfalls = [max(0., correction-max(0., gain)) for correction, gain in
                  zip(model["correction"], gains, strict=True)]
    # The same loss may also be represented by the header-specific fit.
    residual = max(caution, .5*fmean(shortfalls) + .5*max(shortfalls))
    return residual + capacity_risk if capacity_risk else residual


def bind(screen, parent):
    if "feedback" in screen and screen["feedback"]["parent"] != parent:
        raise ValueError("latency feedback belongs to a different parent")
