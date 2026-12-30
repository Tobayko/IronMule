"""Independent scoring of all retained, excluded and withheld rows."""

from collections import Counter
from math import fsum, isfinite
from statistics import median

from ironmule._experience_store import encode, sha
from ironmule.resource_roofline import _nat, _require

from . import dream_moe704_predict as study


def _error(values):
    _require(values and all(isfinite(x) for x in values))
    return {
        "n": len(values),
        "bias": fsum(values) / len(values),
        "mae": fsum(map(abs, values)) / len(values),
        "worst": max(map(abs, values)),
    }


def _verify_fit(markers, train, frozen):
    """Check KKT conditions without using the minimizer."""
    features = frozen["shape"]
    points = [m for m in markers if m.training]
    _require(
        len(points) == len(train) == 25
        and set(frozen["fit"]) == set(study.CHANNELS)
        and sha(encode(train)) == frozen["training"]
    )
    for mode in (*study.CHANNELS, "origin"):
        a, b = (
            (0, frozen["per_token_slope"]) if mode == "origin" else frozen["fit"][mode]
        )
        _require(0 <= a <= 1e15 and 0 <= b <= 1e15)
        k = "tokens" if mode == "origin" else mode
        x = [features[str(m.tokens)]["features"][k] for m in points]
        err = [a + b * z - train[m.key] for m, z in zip(points, x)]
        for idx, c in enumerate((a, b)):
            if mode == "origin" and not idx:
                continue
            g = fsum(e * v**idx for e, v in zip(err, x))
            scale = fsum(train[m.key] * v**idx for m, v in zip(points, x))
            _require(abs(g) <= 1e-10 * scale if c else g >= -1e-10 * scale)
    result = frozen["forecast"]
    _require(set(result) == {m.key for m in markers})
    rates = [(m.tokens, train[m.key]) for m in points]
    for m in markers:
        projected = result[m.key]
        data = features[str(m.tokens)]
        f = data["features"]
        expected = {k: round(a + b * f[k]) for k, (a, b) in frozen["fit"].items()}
        nearest = min(abs(m.tokens - z) for z, _ in rates)
        target = [t for z, t in rates if abs(m.tokens - z) == nearest]
        expected.update(
            mean_ns=round(sum(train.values()) / len(train)),
            median_ns=round(median(train.values())),
            nearest_ns=round(sum(target) / len(target)),
            proportional_ns=round(frozen["per_token_slope"] * m.tokens),
            nominal_cold_ns=round(39 * f["active"] * 1_179_648 * 1e9 / 768_000_000_000),
        )
        _require(
            f["tokens"] == m.tokens
            and data["pair_bytes"] == 1_179_648
            and data["logical_ops"] == 39 * 8 * m.tokens * 2 * 2048 * 1024
            and all(a["foreign"] is True for a in data["by_layer"])
            and len(data["by_layer"]) == 3
            and encode(expected) == encode(projected)
        )
    return result


def grade(proposal, setup, labels):
    _require(sha(encode(labels)) == setup["outcomes"] and len(labels["routes"]) == 37)
    train = setup["controls"]
    marks = tuple(study.Marker(**k) for k in setup["markers"])
    _require(
        len(marks) == 70
        and len({m.key for m in marks}) == 70
        and set(train) == {m.key for m in marks if m.training}
        and set(labels["times"]) == {m.key for m in marks if not m.training}
        and len({(m.protocol, m.device) for m in marks}) == 1
        and all(_nat(v, 1) for v in labels["times"].values())
    )
    gpu = proposal["gpu"]
    _require((marks[0].protocol, marks[0].device) == (gpu["protocol"], gpu["device"]))
    frozen = _verify_fit(marks, train, gpu)

    def group(rows):
        out = [labels["times"][m.key] for m in rows]
        return {
            "actual_ns": sum(out),
            "shapes": {str(k): v for k, v in Counter(m.tokens for m in rows).items()},
            "errors_ns": {
                k: _error([frozen[m.key][k] - t for m, t in zip(rows, out)])
                for k in sorted(frozen[rows[0].key])
            },
        }

    held = [m for m in marks if m.seed == study.HELD]
    novel = [m for m in held if m.tokens in study.NOVEL]
    panels = {
        "held": group(held),
        "novel": group(novel),
        "excluded_first": group(
            [m for m in marks if m.seed == study.WARM and not m.training]
        ),
    }
    panels.update(
        {
            str(q): group([m for m in held if m.tokens == q])
            for q in sorted({m.tokens for m in held})
        }
    )
    wins = all(
        panels[v]["errors_ns"][study.PRIMARY]["mae"] < panels[v]["errors_ns"][k]["mae"]
        for v in ("held", "novel")
        for k in ("uniform_tiles", "tokens")
    )
    cpu = proposal["cpu"]
    _require(
        [x[0] for x in labels["routes"]] == [x[0] for x in setup["graphs"]]
        and len(cpu) == 37
        and set(cpu) == {k for k, _ in labels["routes"]}
    )
    errors = {v: {mode: [] for mode in study.ROUTE_POLICIES} for v in study.GOALS}
    detail = []
    for (key, layers), (_, size) in zip(labels["routes"], setup["graphs"]):
        estimate = cpu[key]
        _require(
            estimate["scope"] == key
            and estimate["features"]["tokens"] == size
            and len(layers) == len(estimate["by_layer"]) == 3
        )
        for layer, (counts, row) in enumerate(zip(layers, estimate["by_layer"])):
            _require(
                study.expert_profile.tiles.size(tuple(counts)) == size
                and row["foreign"] is False
            )
            y = [256 - counts.count(0), sum((n + 7) // 8 for n in counts)]
            pred = row["predictions"]
            for i, k in enumerate(study.GOALS):
                for tag in study.ROUTE_POLICIES:
                    errors[k][tag].append(pred[tag][i] - y[i])
            detail.append([key, layer, size, y, pred])
    report = {
        "panels": panels,
        "priors": proposal["prior"],
        "comparison": "retrospective_same_device",
        "routing": {
            k: {tag: _error(vals) for tag, vals in topic.items()}
            for k, topic in errors.items()
        },
        "shapes": len(cpu),
        "layers": len(detail),
        "predicted": wins,
        "next": "require_new_device_and_workload" if wins else "pause_tile_model",
        "cause": None,
        "hardware_maximum": False,
        **study.NEGATIVE,
    }
    return report, detail
