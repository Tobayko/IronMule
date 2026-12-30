"""Learn small integer models of *instruction counts*, never of GPU time.

A changed image needs a new, observed width table. Map-level agreement
derived from that table is a consistency check, not an independent trial.
"""

from fractions import Fraction


def _check(ok):
    if not ok:
        raise ValueError("unverified dispatch model")


def features(widths):
    """Count work groups, not dispatches. A pair still occupies two slots."""
    _check(type(widths) is dict and 0 < len(widths) <= 17)
    tiles = [0] * 17
    for label, count in widths.items():
        _check(
            type(label) is str
            and label in {str(i) for i in range(17)}
            and type(count) is int
            and 1 <= count <= 512
        )
        tiles[int(label)] = count
    single = sum(tiles[1:9])
    paired = sum(tiles[9:])
    _check(1 <= sum(tiles) + paired <= 512)
    return {
        "empty": tiles[0],
        "single": single,
        "paired": paired,
        "active": single + 2 * paired,
        "pair_columns": sum(n * w for w, n in enumerate(tiles) if w > 8),
        **{f"single_{w}": tiles[w] for w in range(1, 9)},
        **{f"pair_{w}": tiles[w] for w in range(9, 17)},
    }


def _solution(rows, names):
    """Solve exact linear constraints. Forbid unidentified coefficients."""
    matrix = [[Fraction(x[k]) for k in names] + [Fraction(y)] for x, y in rows]
    for j in range(len(names)):
        pivot = next((i for i in range(j, len(matrix)) if matrix[i][j]), None)
        if pivot is None:
            return
        matrix[pivot], matrix[j] = matrix[j], matrix[pivot]
        matrix[j] = [z / matrix[j][j] for z in matrix[j]]
        for i, row in enumerate(matrix):
            if i != j and row[j]:
                matrix[i] = [
                    x - row[j] * v for x, v in zip(row, matrix[j], strict=True)
                ]
    if not any(row[-1] for row in matrix[len(names) :]) and all(
        row[-1].denominator == 1 for row in matrix
    ):
        return {k: int(matrix[i][-1]) for i, k in enumerate(names) if matrix[i][-1]}


def fit(samples, *, target):
    """Return a parsimonious exact explanation or abstain.

    No intercept, no per-example constants and at most one edge class.
    More examples than coefficients are required. No test row is a target.
    """
    _check(type(samples) is list and 0 < len(samples) <= 1024)
    rows = []
    seen = set()
    for sample in samples:
        _check(type(sample) is dict and set(sample) == {"id", "widths", "value"})
        key = sample["id"]
        _check(
            type(key) is str
            and 0 < len(key) <= 64
            and key not in seen
            and type(sample["value"]) is int
            and abs(sample["value"]) <= 1 << 48
        )
        seen.add(key)
        rows.append((features(sample["widths"]), sample["value"]))
    _check(target in ("metadata", "work", "input"))
    core = {
        "metadata": ["empty", "active"],
        "work": ["single", "paired"],
        "input": ["paired", "pair_columns"],
    }[target]
    extras = [None]
    if target == "work":
        extras.extend(
            k
            for k in rows[0][0]
            if k.startswith(("single_", "pair_")) and k != "pair_columns"
        )
    candidates = []
    for edge in extras:
        names = core + ([edge] if edge else [])
        if len(rows) < len(names) + 2:
            continue
        model = _solution(rows, names)
        if model is not None and model not in candidates:
            if edge is None:
                return model
            candidates.append(model)
    if len(candidates) == 1:
        return candidates[0]


def predict(model, widths):
    row = features(widths)
    _check(
        type(model) is dict
        and all(
            k in row and type(v) is int and abs(v) <= 1 << 48 for k, v in model.items()
        )
    )
    return sum(row[k] * v for k, v in model.items())


def score(model, holdout, training_ids):
    """No leakage from duplicated observations or silent dropping of misses."""
    _check(type(holdout) is list and 0 < len(holdout) <= 1024 and training_ids)
    seen = set(training_ids)
    _check(len(seen) == len(training_ids))
    error = []
    for row in holdout:
        key = row["id"]
        value = row["value"]
        _check(type(key) is str and key and key not in seen and type(value) is int)
        seen.add(key)
        error.append(predict(model, row["widths"]) - value)
    return {
        "size": len(error),
        "misses": sum(x != 0 for x in error),
        "absolute": sum(abs(x) for x in error),
        "largest": max(abs(x) for x in error),
    }


def estimate(histogram, lookups, *, image):
    """Bind the prediction to the exact compiled set and expressed outcomes."""
    _check(
        type(image) is str
        and len(image) == 64
        and set(image) <= set("0123456789abcdef")
        and lookups["image"] == image
        and lookups["usable_offline"] is True
        and set(lookups["models"]) == {"input", "issued", "enabled", "metadata"}
    )
    return {k: predict(model, histogram) for k, model in lookups["models"].items()}


def calibrate(panel, *, image, split):
    """Retrospective compression of one profile. Never controls admission."""
    _check(
        type(panel) is list and type(split) is int and 5 <= split < len(panel) <= 1024
    )
    required = {"id", "widths", "input", "issued", "enabled", "metadata"}
    _check(all(type(row) is dict and set(row) == required for row in panel))
    fields = sorted(required - {"id", "widths"})
    models = {}
    results = {}
    for metric in fields:
        rows = [
            {"id": r["id"], "widths": r["widths"], "value": r[metric]} for r in panel
        ]
        fit_rows = rows[:split]
        test = rows[split:]
        ids = [r["id"] for r in fit_rows]
        target = metric if metric in ("input", "metadata") else "work"
        model = fit(fit_rows, target=target)
        if model is not None:
            models[metric] = model
        results[metric] = {
            "no_correction": score({}, test, ids),
            "fit": score(model, test, ids) if model is not None else None,
        }
    result = {
        "models": models,
        "validation": results,
        "image": image,
        "size": len(panel),
        "fit_size": split,
        "usable_offline": len(models) == len(fields)
        and all(t["fit"]["misses"] == 0 for t in results.values()),
        "independent_replications": 0,
        "device_prediction": None,
        "ttft": None,
        "adopt": False,
    }
    if result["usable_offline"]:
        for row in panel:
            _check(
                estimate(row["widths"], result, image=image)
                == {k: row[k] for k in fields}
            )
    return result
