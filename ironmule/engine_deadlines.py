"""What fraction of which operator could affect a failed delivery?

A fixed-clock impossibility check, never a forecast of executable speed.
Measure the four disjoint families on B only. The physical A and AA
clocks are untouched. Every result remains an offline diagnostic.
"""

from collections import Counter
from itertools import combinations
from statistics import median

from . import engine_evidence as stream
from ._experience_store import encode, sha
from .trial_history import require

UNIT = 1_000_000
BEYOND = UNIT + 1
FAMILIES = stream.FAMILIES
GROUPS = tuple(
    g for n in range(1, len(FAMILIES) + 1) for g in combinations(FAMILIES, n)
)
SINGLES = GROUPS[: len(FAMILIES)]


def _clocks(row):
    # Doubled median values keep an even sample exact up to the full input bound.
    values = {k: row[k] for k in ("wall", "prefill", "cpu", "span")}
    for label, metric in (("first", "ttft"), ("finish", "latency")):
        v = sorted(row[label])
        n = len(v)
        values[label] = v[-1]
        values[metric + "_p95"] = v[(95 * n - 1) // 100]
        values[metric + "_median_x2"] = v[(n - 1) // 2] + v[n // 2]
        values.update({f"{label}{i}": x for i, x in enumerate(row[label])})
    return values


def _exposure(row):
    """Cumulative service in each slot's past. Do not add slot clocks."""
    elapsed = [0] * len(FAMILIES)
    cpu = [0] * len(FAMILIES)
    parts = {}
    for segment in row["prefills"]:
        for j in range(len(FAMILIES)):
            elapsed[j] += segment["wall"][j]
            cpu[j] += segment["cpu"][j]
        for slot in segment["slots"]:
            parts[f"first{slot}"] = list(elapsed)
    for slot in range(len(row["finish"])):
        parts[f"finish{slot}"] = list(elapsed)
    for name in ("wall", "prefill", "span"):
        parts[name] = list(elapsed)
    parts["cpu"] = list(cpu)
    return parts


def _floor(loss, work):
    """Smallest uniform integer ppm for a strict win, with all else fixed."""
    if loss < 0:
        return 0
    if work <= loss:
        return BEYOND
    return (loss * UNIT) // work + 1


def _overcome(gaps, parts, ids):
    # Strict improvement over both controls on every slot implies strict
    # improvement over each corresponding order statistic, including p95.
    return max(
        (_floor(gap, sum(parts[key][i] for i in ids)) for key, gap in gaps), default=0
    )


def direction(rows):
    a, b, aa = rows
    clocks = [_clocks(row) for row in rows]
    margins = {k: min(x[k] for x in clocks[::2]) - v for k, v in clocks[1].items()}
    violations = [k for k, v in margins.items() if v <= 0]
    extra = [k for k in ("cpu", "span") if k in violations]
    effective = sum(s["saved"] for s in b["prefills"])
    if not effective:
        extra.append("no_work_removed")
    lost = [k for k in violations if k not in ("cpu", "span")]
    parts = _exposure(b)
    gaps = [(k, -margins[k]) for k in parts if margins[k] <= 0]
    require(bool(gaps) == bool(violations))
    floors = {
        "+".join(group): _overcome(gaps, parts, tuple(FAMILIES.index(v) for v in group))
        for group in GROUPS
    }
    # Decompose signed time against the SAME wall control. If equal, A first.
    faster = aa if aa["wall"] < a["wall"] else a
    effect = None
    if a["arm"] in ("sham", "both"):
        initial = faster["initial"] - b["initial"]
        residual = (faster["wall"] - faster["initial"]) - (b["wall"] - b["initial"])
        require(initial + residual == margins["wall"])
        effect = {
            "control": "A" if faster is a else "AA",
            "initial_ns": initial,
            "other_ns": residual,
            "wall_ns": margins["wall"],
            "beats_both_initial": b["initial"] < min(a["initial"], aa["initial"]),
        }
    positions = {
        k: (
            "tie"
            if clocks[1][k] in (clocks[0][k], clocks[2][k])
            else "above_both"
            if clocks[1][k] > max(clocks[0][k], clocks[2][k])
            else "between"
        )
        for k in violations
    }
    return {
        "margins": margins,
        "misses": lost,
        "positions": positions,
        "extra": extra,
        "tiles_saved": effective,
        "parts": parts,
        "floors": floors,
        "effect": effect,
        "clock_pass": not violations,
        "all_checks": not lost and not extra,
    }


def panels(data, split):
    """Consume only the selected half. Never fit a family on the holdout."""
    result = []
    for i, task in enumerate(data["tasks"]):
        if task["split"] != split:
            continue
        for block in task["blocks"]:
            for order, indices in enumerate(stream.TRIPLETS):
                rows = [block["runs"][k] for k in indices]
                result.append(
                    {
                        "task": i,
                        "cycle": block["cycle"],
                        "slot": block["slot"],
                        "order": order,
                        "base": block["control"],
                        "charged_ns": sum(x["span"] for x in rows),
                        **direction(rows),
                    }
                )
    return result


def opportunity(rows, group):
    ids = [FAMILIES.index(v) for v in group]
    key = "+".join(group)
    costs = [row["floors"][key] for row in rows]
    impossible = Counter(
        row["task"] for row, c in zip(rows, costs, strict=True) if c == BEYOND
    )
    amount = sum(sum(r["parts"]["wall"][j] for j in ids) for r in rows)
    return {
        "worst_task_outside": max(impossible.values(), default=0),
        "outside": sum(impossible.values()),
        "capped_ppm_sum": sum(costs),
        "observed_ns": amount,
        "needed_ppm": None if impossible else max(costs),
        "clocks_already_passed": costs.count(0),
    }


def choose(choices):
    """Rank clock bounds. They are never program scores."""

    def rank(name):
        x = choices[name]
        return (
            x["worst_task_outside"],
            x["outside"],
            x["capped_ppm_sum"],
            -x["observed_ns"],
            FAMILIES.index(name),
        )

    if all(choices[c]["capped_ppm_sum"] == 0 for c in FAMILIES):
        return None
    return min(FAMILIES, key=rank)


def _contrasts(rows):
    effects = [r["effect"] for r in rows]
    times = ("initial_ns", "other_ns", "wall_ns")
    return {
        "directions": len(rows),
        "operator_faster_than_both": sum(e["beats_both_initial"] for e in effects),
        "operator_faster_wall_miss": sum(
            e["beats_both_initial"] and e["wall_ns"] <= 0 for e in effects
        ),
        "operator_faster_time_miss": sum(
            e["beats_both_initial"] and bool(r["misses"])
            for e, r in zip(effects, rows, strict=True)
        ),
        "wall_faster": sum(e["wall_ns"] > 0 for e in effects),
        "matched_totals": {k: sum(e[k] for e in effects) for k in times},
        "median_ns": {k: median(e[k] for e in effects) for k in times},
    }


def _control(rows):
    return {
        "directions": len(rows),
        "time_pass": sum(not r["misses"] for r in rows),
        "all_clocks": sum(r["clock_pass"] for r in rows),
        "with_effect": sum(r["all_checks"] for r in rows),
        "order_pairs": sum(
            a["all_checks"] and b["all_checks"]
            for a, b in zip(rows[::2], rows[1::2], strict=True)
        ),
        "no_work_removed": sum(not r["tiles_saved"] for r in rows),
        "violations": dict(Counter(k for r in rows for k in r["positions"])),
        "loss_position": dict(
            Counter(v for r in rows for v in r["positions"].values())
        ),
    }


def summarize(rows):
    return {
        "directions": len(rows),
        "observations": 3 * len(rows),
        "charged_ns": sum(r["charged_ns"] for r in rows),
        "response_sha256": sha(encode(rows)),
        "per_control": {
            v: _control([r for r in rows if r["base"] == v]) for v in stream.CONTROLS
        },
        "incremental": {
            v: _contrasts([r for r in rows if r["base"] == v]) for v in ("both", "sham")
        },
        "bounds": {"+".join(g): opportunity(rows, g) for g in GROUPS},
    }


def study(data):
    chosen = panels(data, "selection")
    training = summarize(chosen)
    budget = training["bounds"]
    family = choose(budget)
    largest = max(FAMILIES, key=lambda k: budget[k]["observed_ns"])
    attempts = training["directions"] - budget[largest]["clocks_already_passed"]
    if family is None or budget[family]["outside"] == attempts:
        action = "pause"
    elif budget[family]["outside"]:
        action = "localize_only"
    else:
        action = "investigate_only"
    plan = {
        "choice": family,
        "exposure_baseline": largest,
        "action": action,
        "training_labels": training["response_sha256"],
        "counterfactual_only": True,
    }
    freeze = sha(encode(plan))
    fresh = panels(data, "holdout")
    transfer = summarize(fresh)
    return {
        "source": "offline_cold_cpu_exposure",
        "identity": data["identity"],
        "plan": plan,
        "selection_sha256": freeze,
        "selection": training,
        "holdout": transfer,
        "activation_allowed": False,
        "watcher_updates": 0,
        "training_updates": 0,
        "launch_authorized": False,
        "actual_cause_proven": False,
        "measured_gain": None,
        "g2": False,
    }, chosen + fresh


def report(payload, expected):
    data = stream.decode(payload, expected)
    result, _ = study(data)
    return result
