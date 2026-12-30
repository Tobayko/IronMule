"""One fixed two-interval diagnosis before the reverse HTTP order is scored.

The alternative interventions are arithmetic bounds, not measured implementations.
Training and scoring give equal weight to devices. The repeated device, singleton
and earlier studies are excluded from both fitting and primary assessment.
"""

from statistics import fmean, median

from ironmule._experience_store import encode, sha

from . import dream_coupled_clocks as clocks

http, need = clocks.http, clocks.need
TRAIN = (
    "cuda",
    "pair",
    "dual",
    "adaptive",
    "stagger-retry",
    "retained",
    "join",
    "fifo",
)
HELD = ("tail", "early", "odd", "width", "adapt", "twin", "short28", "before30")
EXTRA = ("35b", "wake29")
INDICES = tuple(range(len(clocks.PAIRS)))
BASES = ("repeat", "history", "grid", "random")


def archive():
    data = http.history()
    pins = http.inputs()
    http.validate(data, pins, http.archive.origin.load())
    rows = {r["bundle"]: r for r in data["main"]}
    order = TRAIN + HELD + EXTRA
    need(set(pins["main"]) == {"mixed-" + k for k in order}, "cohort")
    sources = [rows[pins["main"]["mixed-" + name]] for name in order]
    need(
        len({c["device"] for c in sources[:16]}) == 16
        and all(c["device"] == sources[4]["device"] for c in sources[16:]),
        "repeated card",
    )
    need(
        all(
            len(c["attempts"]) == 3
            and all(p["mixed_tps_gated"] for t in c["attempts"] for p in t["rounds"])
            for c in sources[:16]
        ),
        "incomplete primary series",
    )
    return sources + data["separate"]


def _curve(device):
    return [t["orders"][1]["loss"] for t in device]


def means(train):
    return [fmean(fmean(row[i] for row in _curve(c)) for c in train) for i in INDICES]


def fit(train):
    need(len(train) == 8 and all(len(c) == 3 for c in train), "training split")
    # Cross-fitted least squares for a single convex history weight.
    folds = []
    for i, held in enumerate(train):
        h = means(train[:i] + train[i + 1 :])
        examples = [
            (p - x, y - x)
            for t in held
            for p, x, y in zip(
                h, t["orders"][0]["loss"], t["orders"][1]["loss"], strict=True
            )
        ]
        folds.append(
            {
                "signal": fmean(u * v for u, v in examples),
                "power": fmean(u * u for u, _ in examples),
            }
        )
    power = fmean(f["power"] for f in folds)
    weight = (
        min(1.0, max(0.0, fmean(f["signal"] for f in folds) / power)) if power else 0.0
    )
    return {"weight": weight, "history": means(train), "folds": folds}


def predict(model, forward):
    need(
        len(forward) == len(INDICES) and all(0 <= v < 1e6 for v in forward),
        "first order",
    )
    w = model["weight"]
    need(0 <= w <= 1, "mixture")
    forecast = [
        x * (1 - w) + p * w for x, p in zip(forward, model["history"], strict=True)
    ]

    def pick(values):
        return min(INDICES, key=lambda i: (values[i], i))

    return {
        "dream": pick(forecast),
        "repeat": pick(forward),
        "grid": 0,
        "history": pick(model["history"]),
        "predicted": forecast,
        "echo": forward,
    }


def plans(model, cards):
    return [[predict(model, t["orders"][0]["loss"]) for t in c] for c in cards]


def score(proposal, actual):
    target = actual["loss"]
    best = min(target)
    result = {}
    for k in ("dream", *BASES):
        ids = INDICES if k == "random" else [proposal[k]]
        value = fmean(target[i] for i in ids)
        result[k] = {
            "residual": value,
            "regret": value - best,
            "best_share": fmean(float(target[i] == best) for i in ids),
            "impossible": fmean(float(actual["pairs"][i] is None) for i in ids),
        }
    return {
        **result,
        "mae": {
            k: fmean(abs(u - v) for u, v in zip(proposal[k], target, strict=True))
            for k in ("predicted", "echo")
        },
    }


def average(rows):
    return {
        k: {m: fmean(row[k][m] for row in rows) for m in sub}
        for k, sub in rows[0].items()
    }


def diagnostic(cards):
    cases = [t for c in cards for t in c]
    rows = [t["both"] for t in cases]
    placebo = [[r["all"] for r in t["placebos"]] for t in cases]
    gains = [r["all"] for r in rows]
    nonzero = [x for x in gains if x]
    return {
        "attempts": len(rows),
        "mixed_loss": len(nonzero),
        "copy_blocked": sum(t["copy_blocked"] for t in cases),
        "both_families": sum(t["copy_blocked"] and t["both"]["all"] > 0 for t in cases),
        "median_positive_uniform": median(nonzero) if nonzero else None,
        "all_above_larger_placebo": sum(
            a > max(p) for a, p in zip(gains, placebo, strict=True)
        ),
        "median_larger_placebo": median(max(p) for p in placebo),
        "duration_binds": sum(
            t["both"]["all"] > t["without_rate"]["all"] for t in cases
        ),
        "duration_adds_handles": sum(
            t["both"]["handles_needed"] > t["without_rate"]["handles_needed"]
            for t in cases
        ),
        "minimum_counts": [
            sum(r["handles_needed"] == n for r in rows) for n in range(7)
        ],
        "impossible": {
            k: sum(r[k] is None for r in rows)
            for k in (
                "first_only",
                "after_only",
                "tail_only",
                "lead_only",
                "lead55_only",
                "both55_and_tail",
            )
        },
        "pair_impossible": [sum(r["pairs"][i] is None for r in rows) for i in INDICES],
    }


def replay():
    raw = archive()
    cards = [[clocks.attempt(t) for t in c["attempts"]] for c in raw]
    training, held = cards[:8], cards[8:16]
    model = fit(training)
    # This check is exclusively about label diversity on the training data.
    old = [p for c in plans(model, training) for p in c]
    changed = {
        k: sum(p["dream"] != p[k] for p in old) for k in ("repeat", "grid", "history")
    }
    forecasts = plans(model, held)
    commitment = sha(encode(forecasts))
    devices = [
        average([score(p, t["orders"][1]) for p, t in zip(f, c, strict=True)])
        for f, c in zip(forecasts, held, strict=True)
    ]
    checks = {
        "distinct_training_choices": all(changed.values()),
        "all_devices": all(
            d["dream"]["regret"] < d[k]["regret"] for d in devices for k in BASES
        ),
        "mae": average(devices)["mae"]["predicted"] < average(devices)["mae"]["echo"],
    }
    return {
        "src": http.HISTORY,
        "training_difference": changed,
        "fit": model,
        "forecasts": forecasts,
        "forecast_hash": commitment,
        "devices": devices,
        "average": average(devices),
        "earlier_four": average(devices[:4]),
        "later_four": average(devices[4:]),
        "checks": checks,
        "retire": not all(checks.values()),
        "diagnostic": {
            "train": diagnostic(training),
            "held": diagnostic(held),
            "primary": diagnostic(cards[:16]),
            "repeat_and_single": diagnostic(cards[16:18]),
            "separate": diagnostic(cards[18:]),
        },
        "intervals": list(clocks.HANDLES),
        "pairs": [list(pair) for pair in clocks.PAIRS],
        "cards": cards,
        "causal_proof": False,
        "service_change": False,
        "training_on_held": False,
    }
