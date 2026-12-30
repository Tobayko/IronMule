"""A shape-only CPU forecast trained on isolated stock controls. No dispatch."""

import zlib
from fractions import Fraction as F
from statistics import mean

from ironmule._experience_store import encode, sha

from . import dream_panel122 as panel
from .dream_match import need

STREAM = "80e4faee174d47c107ce6c6ab6ca0ef6bf4b1ce9d82c03858269ebec9f28e8b8"
DATA = "92b1ec919e1dabeb18809f88793d31386b919400ce9fb3e37668e26592ef2160"
MODES = ("zero", "constant", "raw", "tiles", "joint")


def read(data):
    need(type(data) is bytes and 0 < len(data) < 1 << 20, "invalid timing input")
    d = zlib.decompressobj()
    try:
        raw = d.decompress(data, 1 << 20)
    except zlib.error as exc:
        raise ValueError("invalid compression") from exc
    need(
        d.eof and not d.unused_data and not d.unconsumed_tail and sha(raw) == STREAM,
        "foreign timing input",
    )
    return panel.decode(raw)


def training(rows):
    selected = [
        r
        for r in rows
        if r["receipt"] in panel.TRAIN and r["n"] != 110 and r["arm"] != "B"
    ]
    need(sha(encode(selected)) == DATA, "changed training split")
    return selected


def features(n):
    stats = [panel.geometry.features(n, c) for c in panel.geometry.patterns(n)]
    base = stats[0]
    return [
        tuple(F(s[k] - base[k], base["active"]) for k in ("active", "busy"))
        for s in stats[1:]
    ]


def slowdowns(row):
    t = row["us"]
    return [F(v) / F(t[0]) - 1 for v in t[1:]]


def regression(samples):
    """Solve both no-intercept fits exactly before rounding for transport."""
    xx = xy = yy = xt = yt = F(0)
    for (x, y), t in samples:
        xx += x * x
        xy += x * y
        yy += y * y
        xt += x * t
        yt += y * t
    det = xx * yy - xy**2
    need(det > 0, "singular design")
    return xt / xx, (xt * yy - yt * xy) / det, (yt * xx - xt * xy) / det


def freeze(records):
    """Only receives the predeclared 216 training records, never test clocks."""
    need(sha(encode(records)) == DATA, "training identity")
    targets = [slowdowns(r) for r in records]
    constant = list(map(mean, zip(*targets, strict=True)))
    samples = [
        (f, t)
        for r, s in zip(records, targets, strict=True)
        for f, t in zip(features(r["n"]), s, strict=True)
    ]
    single, a, b = regression(samples)
    predictions = {}
    for n in panel.geometry.ROWS:
        values = []
        for i, (x, y) in enumerate(features(n)):
            values.append(
                {
                    "zero": 0,
                    "constant": float(constant[i]),
                    "raw": float(x),
                    "tiles": float(single * x),
                    "joint": float(a * x + b * y),
                }
            )
        predictions[str(n)] = values
    return {
        "train": DATA,
        "training_ids": list(panel.TRAIN),
        "test_ids": list(panel.TEST),
        "training_widths": sorted({r["n"] for r in records}),
        "observations": len(samples),
        "coefficients": [float(v) for v in (single, a, b)],
        "predictions": predictions,
        "scope": "synthetic_J8_controls_only",
    }


def summarize(items):
    """Balance panels first, widths within each panel, then all observations."""
    panels = {}
    for row in items:
        panels.setdefault(row["receipt"], {}).setdefault(row["n"], []).append(row)
    need(panels, "empty metric")
    return {
        m: mean(
            mean(mean(v["loss"][m] for v in rows) for rows in groups.values())
            for groups in panels.values()
        )
        for m in MODES
    }


def contrasts(rows):
    """Compare shape times across both stock arms at each block and order."""
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("receipt", "n", "block", "order"))
        group = groups.setdefault(key, {})
        need(row["arm"] not in group, "duplicate arm")
        group[row["arm"]] = row["us"]
    robust = ordered = total = 0
    for group in groups.values():
        need(set(group) == {"A", "AA", "B"}, "missing arm")
        low, high = zip(
            *(sorted(pair) for pair in zip(group["A"], group["AA"], strict=True)),
            strict=True,
        )
        for i in (0, 1):
            ordered += int(all(group[m][i] < group[m][i + 1] for m in ("A", "AA")))
            robust += int(low[i + 1] > high[i])
            total += 1
    return {"pairs": total, "ordered": ordered, "separated": robust}


def score(data, frozen):
    rows = read(data)
    need(encode(frozen) == encode(freeze(training(rows))), "foreign prediction")
    held = [r for r in rows if r["receipt"] in panel.TEST]
    arms = {}
    for arm in ("A", "AA", "B"):
        items = []
        for row in held:
            if row["arm"] != arm:
                continue
            n = row["n"]
            for prediction, actual in zip(
                frozen["predictions"][str(n)], slowdowns(row), strict=True
            ):
                loss = {m: abs(v - float(actual)) for m, v in prediction.items()}
                items.append(
                    {
                        "n": n,
                        "order": row["order"],
                        "receipt": row["receipt"],
                        "loss": loss,
                    }
                )
        by_width = {
            str(n): summarize(r for r in items if r["n"] == n)
            for n in panel.geometry.ROWS
        }
        overall = summarize(items)
        target = by_width["110"]
        veto = []
        for k, r in (("all", overall), ("110", target)):
            veto.extend(f"{k}:{m}" for m in MODES[:-1] if r["joint"] >= r[m])
        veto.extend(
            f"{n}:tiles" for n, r in by_width.items() if r["joint"] > r["tiles"]
        )
        arms[arm] = {
            "overall": overall,
            "widths": by_width,
            "orders": [
                summarize(r for r in items if r["order"] == order) for order in range(2)
            ],
            "per_panel": [
                summarize(r for r in items if r["receipt"] == p) for p in panel.TEST
            ],
            "comparisons": len(items),
            "veto": veto,
        }
    return dict(
        arms=arms,
        controls=contrasts(held),
        pair=contrasts([r for r in held if r["n"] == 110]),
        training_panels=len(panel.TRAIN),
        held_panels=len(panel.TEST),
        all_clocks=123 * len(rows),
        distinct_device_ids=len(panel.ALL),
        same_gpu_model=True,
        research_pass=not any(arms[m]["veto"] for m in ("A", "AA")),
        serving=False,
        synthetic_inputs=True,
        retrospective=True,
        independent_architecture=False,
        transfer=None,
        cause_confirmed=False,
        next="pause",
        **panel.geometry.history.p.plan.DENY,
    )
