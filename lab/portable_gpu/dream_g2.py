"""Post-hoc HTTP diagnosis of five archived 35B searches.

The unit is one candidate versus its own two controls in both periods.
A change between periods can reflect the seed, order or drift. A difference
between two trials may also reflect their launch times. Only propose tests.
"""

from __future__ import annotations

import json
import math
from itertools import combinations, product
from pathlib import Path
from statistics import mean

from ironmule._experience_store import encode, sha

from . import generation_bundle, paired_35b, paired_watch, profile_overlap

HISTORY = (
    ("j8", "01bd8b3b7e081f21ae2eec265b5530784d7a793d530ee1005433075f74fae8a6"),
    ("dual", "c42a6c937193ff4f8ce0008cb7084aab9c780367d0d38bf55358dcd9c0068695"),
    *profile_overlap.HISTORY,
)
ORDERS = [",".join(order) for order in paired_watch.ORDERS]
LOADS = (*map(str, paired_35b.WIDTHS), "aggregate", "mixed")
METRICS = paired_35b.HIGHER + paired_35b.LOWER
FOCUS = ("output_tps", "ttft_p50_ms", "ttft_p95_ms")
TAIL = ("26_ttft_ms", "55_ttft_ms", "26_latency_ms", "55_latency_ms")
DENY = {"g2": False, "serving_authorized": False, "qualification_required": True}


def _require(ok, reason):
    if not ok:
        raise ValueError(f"unverified HTTP history ({reason})")


def _period(period, order, seed, split):
    """Match the Watcher's metric direction and stronger-control convention."""
    expected = (*LOADS, "first16", "last2") if split else LOADS
    _require(set(period) == set(expected), "workloads")
    columns = ("A", "B", "AA")  # Always in this order, even during B/A/AA.
    for load, values in period.items():
        fields = (*METRICS, *TAIL) if load == "last2" else METRICS
        _require(set(values) == set(fields), "metric coverage")
        for vector in values.values():
            _require(
                type(vector) is list
                and len(vector) == 3
                and all(
                    type(v) in (float, int) and math.isfinite(v) and v > 0
                    for v in vector
                ),
                "control triple",
            )
    arms = {
        arm: {k: {m: period[k][m][i] for m in METRICS} for k in expected}
        for i, arm in enumerate(columns)
    }
    # Reuse the comparison arithmetic only. Summaries cannot reissue verdicts.
    comparison = paired_watch._performance(arms, order, [])
    gains = {
        k: {m: comparison[k][m]["relative_gain"] for m in METRICS} for k in expected
    }
    if split:
        for metric in TAIL:
            a, b, aa = period["last2"][metric]
            gains["last2"][metric] = (min(a, aa) - b) / min(a, aa)
    return {
        "order": order,
        "seed": seed,
        "gains": gains,
        "regressions": [f"{k}.{m}" for k in LOADS for m in METRICS if gains[k][m] < 0],
        "mixed": {m: period["mixed"][m] for m in FOCUS},
    }


def _trial(name, index, trial):
    expected = ("G1", "veto") if index else ("original", "passed")
    _require(
        (trial["parent"], trial["status"]) == expected
        and trial["correct"] == 636
        and (
            type(trial.get("strategy")) is dict
            if index
            else trial.get("strategy") is None
        )
        and len(trial["measurements"]) == 2,
        "trial coverage",
    )
    split = name in ("short", "wake", "before")
    periods = [
        _period(p, order, seed, split)
        for p, order, seed in zip(
            trial["measurements"], ORDERS, paired_35b.SEEDS, strict=True
        )
    ]
    a, b = [set(p["regressions"]) for p in periods]
    return {
        "id": f"{name}/{index}",
        "parent": trial["parent"],
        "status": trial["status"],
        "strategy": trial.get("strategy"),
        "correct": trial["correct"],
        "orders": periods,
        "both_periods": sorted(a & b),
        "one_period_only": sorted(a ^ b),
    }


def _contrast(left, right, higher):
    """Sensitivity to all four control pairings, including the two stronger controls."""
    a, b, aa = left
    x, y, xx = right
    sign = 1 if higher else -1
    deltas = [sign * (y / r - b / l) for l, r in product((a, aa), (x, xx))]
    return {
        "raw_relative": sign * (y / b - 1),
        "min_delta": min(deltas),
        "max_delta": max(deltas),
    }


def _direction(cells):
    if all(min(c["raw_relative"], c["min_delta"]) > 0 for c in cells):
        return "favorable"
    if all(max(c["raw_relative"], c["max_delta"]) < 0 for c in cells):
        return "adverse"
    return "unresolved"


def _ablate(name, trials):
    """Within a single study, vary one declared knob and hold every other knob fixed."""
    pairs = []
    for (i, left), (j, right) in combinations(enumerate(trials[1:], 1), 2):
        a, b = left["strategy"], right["strategy"]
        _require(set(a) == set(b) and encode(a) != encode(b), "ambiguous plan")
        changed = [key for key in a if encode(a[key]) != encode(b[key])]
        if len(changed) != 1:
            continue
        key = changed[0]
        if a[key] > b[key]:
            i, j, left, right = j, i, right, left
        effects = {}
        for load, metric in product(LOADS, FOCUS):
            cells = [
                _contrast(p[load][metric], q[load][metric], metric in paired_35b.HIGHER)
                for p, q in zip(
                    left["measurements"], right["measurements"], strict=True
                )
            ]
            effects[f"{load}.{metric}"] = {
                "periods": cells,
                "direction": _direction(cells),
            }
        pairs.append(
            {
                "study": name,
                "trials": [f"{name}/{i}", f"{name}/{j}"],
                "factor": key,
                "values": [left["strategy"][key], right["strategy"][key]],
                "contrasts": effects,
            }
        )
    return pairs


def _study(folder, name, pin, previous):
    path = folder / f"rtx-a6000-{name}-35b-20261222.json"
    raw = generation_bundle._read(path, 1 << 20)
    _require(sha(raw) == pin, "archive digest")
    source = json.loads(raw)
    hw = source.get("hardware") or {k: source[k] for k in ("gpu", "cpu", "driver")}
    _require(
        source["sha256"] == paired_watch.MODEL_SHA256
        and hw["gpu"] == "NVIDIA RTX A6000"
        and source["columns"] == ["A", "B", "AA"]
        and source["orders"] == ORDERS
        and source["seeds"] == list(paired_35b.SEEDS)
        and source["copy_schedule"] == list(paired_35b.SCHEDULE)
        and source["repetitions_per_step"] == 2
        and source["http_answers"] == 2544
        and source["qualified_generations"] == 1
        and source["release_authorized"] is False
        and len(source["trials"]) == 4
        and (name not in ("wake", "before") or source["previous"] == previous),
        "study scope",
    )
    trials = [_trial(name, i, t) for i, t in enumerate(source["trials"])]
    return {
        "name": name,
        "artifact": source["artifact"],
        "hardware": hw,
        "evidence_sha256": pin,
        "trials": trials,
    }, source


def _forecast(attempts):
    """A retrospective falsification check. Predict the second period from the first alone."""
    report = {}
    for load, metric in product(LOADS, FOCUS):
        pairs = [[p["gains"][load][metric] for p in t["orders"]] for t in attempts]
        report[f"{load}.{metric}"] = {
            "trials": len(pairs),
            "positive_first": sum(x > 0 for x, _ in pairs),
            "positive_then_nonpositive": sum(x > 0 >= y for x, y in pairs),
            "nonpositive_then_positive": sum(x <= 0 < y for x, y in pairs),
            "mean_absolute_error": mean(abs(x - y) for x, y in pairs),
        }
    return report


def _learn_group(studies, parent):
    """Predict all arms of a study together. One study contributes one unit per cell."""
    cells = {f"{k}.{m}": (k, m) for k, m in product(LOADS, METRICS)}
    rates = {key: [] for key in cells}
    effects = {key: [] for key in cells}
    curve = []

    def forecast():
        return {
            key: {
                "learned": (1 + sum(history)) / (2 + len(history)),
                "recent": history[-1] if history else 0.5,
                "neutral": 0.5,
            }
            for key, history in rates.items()
        }

    for study in studies:
        predictions = forecast()
        trials = [t for t in study["trials"] if t["parent"] == parent]
        _require(len(trials) == (1 if parent == "original" else 3), "comparison group")
        # Worst order is taken per arm, before any averaging. A gain in
        # one order must never conceal a regression in the other.
        worst = {
            key: [min(p["gains"][k][m] for p in t["orders"]) for t in trials]
            for key, (k, m) in cells.items()
        }
        scores = {
            model: mean(
                (predictions[key][model] - (gain < 0)) ** 2
                for key in cells
                for gain in worst[key]
            )
            for model in ("learned", "recent", "neutral")
        }
        curve.append(
            {
                "study": study["name"],
                "past_studies": len(curve),
                "trials": [t["id"] for t in trials],
                "predictions": predictions,
                "brier": scores,
            }
        )
        for key, gains in worst.items():
            rates[key].append(mean(int(g < 0) for g in gains))
            effects[key].append(mean(gains))

    def average(rows):
        return {
            model: mean(row["brier"][model] for row in rows)
            for model in rows[0]["brier"]
        }

    return {
        "curve": curve,
        "mean_brier": average(curve),
        "warm_brier": average(curve[1:]),
        "risks": {
            key: {
                "probability": values["learned"],
                "recent": values["recent"],
                "mean_worst_gain": mean(effects[key]),
            }
            for key, values in forecast().items()
        },
    }


def _learning(studies):
    _require(
        tuple((s["name"], s["evidence_sha256"]) for s in studies) == HISTORY,
        "chronological coverage",
    )
    return {
        "order": [s["name"] for s in studies],
        "target": "Negative relative gain against the stronger local control in either order. Ties are not losses.",
        "method": [
            "For each common load and metric, start with one loss and one non-loss. Add one study's fraction of losses after scoring every arm.",
            "Recent uses just the previous study's loss fraction. All forecasts start at 0.5.",
            "Average squared errors equally across arms and cells, then studies. Warm scores omit the first study.",
            "Mean worst gain averages signed minimum gains across arms, then studies.",
        ],
        "groups": {
            "g1_vs_original": _learn_group(studies, "original"),
            "g2_vs_g1": _learn_group(studies, "G1"),
        },
        "limitations": [
            "Retrospective order follows docs/LAB.md on 2026-12-22. Only wake and before name the previous artifact.",
            "Five selected A6000 studies include only passed G1 and vetoed G2. These conditional risks cannot predict qualification.",
            "Hosts and strategies differ. Metrics share requests and controls. No independent replication or cross-device validation.",
            "Only common workloads are scored. First 16 and final two requests are available in three studies only.",
        ],
        "causal_claim": False,
        "launch_authorized": False,
        **DENY,
    }


def _propose(attempts, pairs, mixed_wins, tail):
    """Bound the queue to one test per mechanism. Never assign a serving plan."""
    by_id = {t["id"]: t for t in attempts}
    proposals = []
    # Challenge the strongest measured mixed candidate that also lost at low load.
    targets = [
        t
        for t in mixed_wins
        if any(p["gains"]["2"]["output_tps"] < 0 for p in t["orders"])
    ]
    if targets:
        t = max(
            targets,
            key=lambda x: min(p["gains"]["mixed"]["output_tps"] for p in x["orders"]),
        )
        proposals.append(
            {
                "study": t["id"].split("/")[0],
                "trials": [t["id"]],
                "factor": "two-client dispatch",
                "control": "unchanged candidate",
                "treatment": "retain G1 when exactly two clients are active",
                "target": "2.output_tps",
                "prediction": "recover G1 throughput at two clients while retaining mixed gains",
                "falsifier": "any order loses two-client throughput or fails to improve mixed throughput",
            }
        )
    if tail and tail["candidate"] == "paired-prefix":
        proposals.append(
            {
                "study": "short/wake/before",
                "trials": [
                    t["id"] for t in attempts if "last2" in t["orders"][0]["gains"]
                ],
                "factor": "paired prefix",
                "control": "serial short-first prefill",
                "treatment": "prefill both first prefixes together, with the same kernels and policy",
                "target": "last2.55_ttft_ms",
                "prediction": "reduce the longer prompt wait without raising the pair maximum",
                "falsifier": "any order fails to reduce the longer wait or raises the pair maximum",
            }
        )
    # Recheck the largest adverse single-factor contrast in each family.
    for knob in sorted({p["factor"] for p in pairs}):
        adverse = [
            (max(c["max_delta"] for c in stat["periods"]), target, pair)
            for pair in pairs
            if pair["factor"] == knob
            for target, stat in pair["contrasts"].items()
            if stat["direction"] == "adverse"
        ]
        if adverse:
            _, target, match = min(adverse, key=lambda row: row[:2])
            low, high = (by_id[key]["strategy"] for key in match["trials"])
            proposals.append(
                {
                    "study": match["study"],
                    "trials": match["trials"],
                    "factor": knob,
                    "control": high.copy(),
                    "treatment": low.copy(),
                    "target": target,
                    "prediction": "removing the higher setting improves the target",
                    "falsifier": "any order fails to improve against both fresh controls",
                }
            )
    return [
        {**p, "orders": ORDERS.copy(), "requires_fresh_g1": True, **DENY}
        for p in proposals
    ]


def run(folder=profile_overlap.RESULTS):
    """Read only pinned public summaries. All results are diagnostic, including G1 gains."""
    studies, pairs, split = [], [], []
    previous = None
    for name, pin in HISTORY:
        study, source = _study(Path(folder).absolute(), name, pin, previous)
        previous = study["artifact"]
        studies.append(study)
        pairs.extend(_ablate(name, source["trials"]))
        if name in ("short", "wake", "before"):
            split.append(source)
    tail = profile_overlap._diagnose(split)
    _require(len({s["artifact"] for s in studies}) == len(HISTORY), "repeated study")
    attempts = [t for s in studies for t in s["trials"][1:]]
    mixed_wins = [
        t
        for t in attempts
        if all(p["gains"]["mixed"]["output_tps"] > 0 for p in t["orders"])
    ]
    return {
        "version": "dream-g2-http-v1",
        "model_sha256": paired_watch.MODEL_SHA256,
        "studies": studies,
        "ablations": pairs,
        "forecast_check": _forecast(attempts),
        "learning": _learning(studies),
        "tail": tail,
        "proposals": _propose(attempts, pairs, mixed_wins, tail),
        "summary": {
            "g1_passed": len(studies),
            "g2_vetoed": len(attempts),
            "answers_correct": sum(t["correct"] for s in studies for t in s["trials"]),
            "mixed_throughput_wins_both": [t["id"] for t in mixed_wins],
            "two_client_loss_any": sum(
                any(p["gains"]["2"]["output_tps"] < 0 for p in t["orders"])
                for t in attempts
            ),
            "two_client_loss_both": sum(
                "2.output_tps" in t["both_periods"] for t in attempts
            ),
        },
        "limitations": [
            "Post-hoc comparisons of archived summaries. Correctness is the archived count.",
            "Order and seed vary together. Control ranges only check sensitivity and have no probability interpretation.",
            "Trials were not randomized factorial experiments. Similar hardware labels need not identify a board.",
            "Repeat any proposed contrast in both directions with fresh G1 and both controls on one GPU.",
        ],
        "causal_claim": False,
        "launch_authorized": False,
        **DENY,
    }
