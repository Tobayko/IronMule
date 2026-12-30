"""Prediction audit of the Q8 interventions, independent of winner selection.

All forecasts are sealed before the entire second panel. Only the scorer
gets validation outcomes. All eight arms are included, even on a failed
proposal. Interventions in a replay do not establish hardware transfer.
"""

from itertools import product
from statistics import mean, median

from ironmule._experience_store import encode, sha

from . import dream_compact_study as study
from .dream_match import need

WIDTHS = study.audit.WIDTHS
VALID = tuple(range(8, 16))
# Space out training widths and hold both shapes of a width together.
BANDS = ((0, 7), (0, 7, 2, 5), tuple(range(8)))


def _effects(shape, cases):
    """Retain sign changes by load even if the global contrast cancels."""
    keys = ("stage_weights", "cache_offset", "wide")
    out = {}
    for name, evidence in shape["contrasts"].items():
        values = evidence["by_case"]
        need(
            len(values) == len(cases) == 8 and set(name.split("_and_")) <= set(keys),
            "wrong contrast",
        )
        out[name] = {
            group: median(
                x for i, x in zip(cases, values, strict=True) if match(WIDTHS[i])
            )
            for group, match in (
                ("pooled", lambda n: True),
                ("small", lambda n: n <= 110),
                ("large", lambda n: n > 110),
            )
        }
    need(len(out) == 7, "missing interaction")
    return out


def _questions(e):
    return {
        "stage_helps": e["stage_weights"]["pooled"],
        "offset_helps_more_small": e["cache_offset"]["small"]
        - e["cache_offset"]["large"],
        "four_rows_help_more_large": e["wide"]["small"] - e["wide"]["large"],
    }


def freeze(training, table, hardware, design, fit, load):
    """No registration on fewer or more observations than planned."""
    need(
        training["held_out"] is False and training["cases"] == list(range(8)),
        "bad training",
    )
    effects = {k: _effects(v, training["cases"]) for k, v in training["shapes"].items()}
    forecasts = []
    for group in BANDS:
        indices = tuple(sorted(group))
        subset = {key: v for key, v in table.items() if key[0] in indices}
        _, model = fit(subset, hardware, design, indices)
        rows = []
        for i, k, a in product(VALID, range(2), study.ARMS):
            x = load(i, k)
            rows.append(
                {
                    "case": i,
                    "shape": k,
                    "arm": a,
                    "unit": x.unit_ns,
                    "prediction": model.predict(x.features(a, True)),
                }
            )
        forecasts.append(
            {
                "widths": [WIDTHS[i] for i in indices],
                "samples": len(subset),
                "model": sha(encode(model.state())),
                "rows": rows,
            }
        )
    return {
        "effects": effects,
        "learning": forecasts,
        "hypotheses": {k: _questions(v) for k, v in effects.items()},
    }


def _sign(x):
    return int(x > 0) - int(x < 0)


def _point(row, label):
    p = row["prediction"]
    return {
        "saving_mae": abs(p["saving"] - label.saving),
        "worst_mae": abs(p["worst"] - label.worst),
        "brier": (p["probability"] - float(label.success)) ** 2,
        "cost_mae": abs(p["expected_cost_fraction"] - label.elapsed / row["unit"]),
        "incoherent": int(p["worst"] > p["saving"]),
    }


def curve(training_forecasts, table):
    """Whole-width sensitivity. No claim from a pooled prediction average."""
    need(
        [v["samples"] for v in training_forecasts] == [32, 64, 128],
        "missing training point",
    )
    data = {}
    for stage in training_forecasts:
        items = {}
        for row in stage["rows"]:
            key = row["case"], row["shape"], row["arm"]
            need(key not in items, "duplicate prediction")
            items[key] = _point(row, table[key])
        need(set(items) == set(table) and len(items) == 128, "missing arm")
        data[stage["samples"]] = items

    def aggregate(predicate):
        def avg(items):
            rows = [r for (i, k, _), r in items.items() if predicate(i, k)]
            return {key: mean(r[key] for r in rows) for key in rows[0]}

        return {str(n): avg(rows) for n, rows in data.items()}

    parts = {"pooled": aggregate(lambda i, k: True)}
    for kind in (0, 1):
        parts[f"shape_{kind}"] = aggregate(lambda i, k, target=kind: k == target)
    for skip in VALID:
        parts[f"without_{WIDTHS[skip]}"] = aggregate(lambda i, k, skip=skip: i != skip)
    trend = {
        key: all(s["128"][key] < s["64"][key] < s["32"][key] for s in parts.values())
        for key in parts["pooled"]["128"]
    }
    return {
        "predictions": 384,
        "scores": parts,
        "consistent_decrease": trend,
        "support": "same_cpu",
    }


def evaluate(plan, forward, table):
    need(
        forward["held_out"] is True and tuple(forward["cases"]) == VALID,
        "bad validation",
    )
    results = {}
    for k, shape in forward["shapes"].items():
        expected = plan["effects"][k]
        measured = _effects(shape, forward["cases"])
        checks = _questions(measured)
        results[k] = {
            "observed": measured,
            "directions": {
                name: {
                    part: {
                        "error": value - expected[name][part],
                        "same_sign": _sign(value) == _sign(expected[name][part]) != 0,
                    }
                    for part, value in items.items()
                }
                for name, items in measured.items()
            },
            "hypotheses": {
                key: {
                    "observed": v,
                    "predicted": plan["hypotheses"][k][key],
                    "positive_in_both": v > 0 and plan["hypotheses"][k][key] > 0,
                }
                for key, v in checks.items()
            },
        }
    return {
        "shape": results,
        "learning": curve(plan["learning"], table),
        "adopt": False,
        "validated_transfer": False,
        "cause_confirmed": False,
    }
