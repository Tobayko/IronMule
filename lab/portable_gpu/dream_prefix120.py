"""One retrospective CPU calibration on archived GPU clocks. No execution rights."""

from collections import Counter
from io import BytesIO
from math import log2
from statistics import mean
from zipfile import ZipFile

from ironmule._experience_store import sha

from . import dream_cost119 as costs
from .dream_match import need

MODES = ("fixed", "width", "raw", "calibrated", "chance")
STATS = ("mse", "mistake", "missed_share")
COUNT = 4


def split(batch, symbols, ref):
    """Stop observing time at the fifth anchor's start, before any label events."""
    spent = [Counter(), Counter()]
    edges = []
    end = 0
    for start, length, index in batch["events"]:
        need(
            start >= end and length > 0 and start + length <= batch["span_ns"],
            "overlap",
        )
        end = start + length
        category, _ = costs.tag(symbols[index])
        if category == "q4":
            edges.append((start, end))
        elif 0 < len(edges) < 39:
            spent[int(len(edges) > COUNT)][category] += length
    need(len(edges) == 39, "missing launch")
    prefix_end = edges[COUNT][0]

    def elapsed(i, j):
        return sum(edges[k][0] - edges[k - 1][1] for k in range(i + 1, j + 1))

    for phase, piece in enumerate(spent):
        width = elapsed(COUNT, 38) if phase else elapsed(0, COUNT)
        need(
            0 < piece.total() <= width and piece["dense"] > 0 and piece["q5"] > 0,
            "empty phase",
        )
        piece["uncovered"] = width - piece.total()
    need(spent[0] + spent[1] == Counter(ref["interior"]), "incomplete partition")
    return {
        "seed": ref["seed"],
        "wave": ref["wave"],
        "ordinal": ref["ordinal"],
        "width": ref["width"],
        "observed_until_ns": prefix_end,
        "marker_ns": ref["span"],
        "prefix": dict(spent[0]),
        "suffix": dict(spent[1]),
    }


def ratio(cost):
    d, q = cost["dense"], cost["q5"]
    need(type(d) is int and type(q) is int and min(d, q) > 0, "invalid cost")
    return (d - q) / (d + q)


def estimate(training, seed, wave, width, prefix):
    """The prediction API has no access to the target suffix."""
    need(
        seed in costs.prior.SEEDS
        and training
        and all(
            r["seed"] in costs.prior.SEEDS
            and r["seed"] != seed
            and r["width"] != width
            and r["wave"] != wave
            for r in training
        ),
        "leakage",
    )
    freq = Counter(r["width"] for r in training)
    weights = [1 / (len(freq) * freq[r["width"]]) for r in training]
    y = [ratio(r["suffix"]) for r in training]
    target = ratio(prefix)

    def dot(vals):
        return sum(w * v for w, v in zip(weights, vals, strict=True))

    center = dot(y)

    def fit(vals):
        midpoint = dot(vals)
        x = [v - midpoint for v in vals]
        spread = dot([v * v for v in x])
        need(spread > 0, "singular feature")
        slope = dot([u * (v - center) for u, v in zip(x, y, strict=True)]) / spread
        return [center - slope * midpoint, slope]

    a, b = fit([ratio(r["prefix"]) for r in training])
    c, d = fit([log2(r["width"] / 64) for r in training])
    return {
        "predictions": {
            "fixed": center,
            "width": c + d * log2(width / 64),
            "raw": target,
            "calibrated": a + b * target,
            "chance": 0.0,
        },
        "coefficients": {"width": [c, d], "calibrated": [a, b]},
        "train_widths": sorted(freq),
        "train_calls": len(training),
    }


def score(predictions, truth):
    result = {}
    for method in MODES:
        f = predictions[method]
        loss = 0.5 if method == "chance" else int((f >= 0) != (truth >= 0))
        result[method] = {
            "mse": (f - truth) ** 2,
            "mistake": loss,
            "missed_share": abs(truth) * loss,
        }
    return result


def summarize(rows):
    need(rows, "empty split")
    widths = sorted({r["width"] for r in rows})

    def aggregate(mode, stat):
        return mean(
            mean(r["scores"][mode][stat] for r in rows if r["width"] == width)
            for width in widths
        )

    return {m: {k: aggregate(m, k) for k in STATS} for m in MODES}


def fit_folds(data):
    folds = []
    for row in data:
        seed, wave, width = row["seed"], row["wave"], row["width"]
        training = [
            t
            for t in data
            if t["seed"] != seed and t["width"] != width and t["wave"] != wave
        ]
        values = estimate(training, seed, wave, width, row["prefix"])
        actual = ratio(row["suffix"])
        folds.append(
            {
                **row,
                **values,
                "truth": actual,
                "scores": score(values["predictions"], actual),
            }
        )
    overall = summarize(folds)
    grouped = {
        k: {
            str(val): summarize([r for r in folds if r[k] == val])
            for val in sorted({r[k] for r in folds})
        }
        for k in ("seed", "width", "wave")
    }
    metrics = ("mse", "missed_share")
    better = all(
        overall["calibrated"][k] < overall[control][k]
        for k in metrics
        for control in ("fixed", "width", "raw")
    )
    stable = all(
        r["calibrated"][k] <= r["raw"][k]
        for r in grouped["seed"].values()
        for k in metrics
    )
    retain = (
        better
        and stable
        and overall["calibrated"]["missed_share"] < overall["chance"]["missed_share"]
    )
    return {
        "folds": folds,
        "overall": overall,
        "groups": grouped,
        "retained_for_research": retain,
        "prefix_cost_ns": sum(r["observed_until_ns"] for r in data),
        "total_ns": sum(r["marker_ns"] for r in data),
        "source": costs.prior.CAPTURE,
        "retrospective": True,
        "independent_hardware": False,
        "service_transfer": None,
        "cause_confirmed": False,
        "next": "pause",
        **costs.prior.device.parent.p.plan.DENY,
    }


def audit(raw, reference):
    need(sha(raw) == costs.prior.CAPTURE, "unmatched hardware trace")
    samples = []
    with ZipFile(BytesIO(raw)) as archive:
        groups = {}
        seen = set()
        for row in reference["rows"]:
            key = (row["seed"], row["wave"], row["ordinal"])
            need(key not in seen, "duplicate call")
            seen.add(key)
            name = f"{key[0]}-{key[1]}.json"
            if name not in groups:
                groups[name] = costs.prior.device.gpu.history._json(archive.read(name))
            item = groups[name]
            b = item["batches"][key[2]]
            need(
                row["width"] == b["prompt"]
                and b["span_ns"] == row["span"]
                and not b["decode"],
                "wrong batch",
            )
            samples.append(split(b, item["symbols"], row))
    need(
        Counter(r["width"] for r in samples) == costs.WIDTHS and len(groups) == 12,
        "incomplete experiment",
    )
    return fit_folds(samples)
