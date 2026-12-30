"""Reconstruct per-rank predictions from observed assignments before consulting outcomes."""

import math
import re

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_prefill_worker as w
from .dream_match import need

obs = w.observe
THRESHOLDS = range(2, 18)
SEEDS = w.trace.data.SEEDS


def fingerprint(x):
    return isinstance(x, str) and re.fullmatch("[a-f0-9]{64}", x) is not None


def index(records, instrument):
    schedule = list(w.panels(instrument))
    n = len(schedule)
    need(len(records) == 2 * n, "incomplete counterbalance")
    lookup = {}
    for i, key in enumerate(schedule):
        a, b = records[i], records[-1 - i]
        need(
            a["reverse"] is False
            and b["reverse"] is True
            and encode(a["key"]) == encode(key)
            and encode({**a, "reverse": True}) == encode(b),
            "unstable reverse",
        )
        ends = a["ends"]
        need(
            len(ends) == 2
            and all(
                len(e["first"]) == 4
                and len(e["second"]) == 2
                and all(fingerprint(h) for h in e["first"] + e["second"])
                for e in ends
            ),
            "endpoint coverage",
        )
        for left, right, diff, same in zip(
            ends[0]["first"],
            ends[1]["first"],
            a["max_abs"],
            a["same_argmax"],
            strict=True,
        ):
            need(
                type(diff) is float
                and math.isfinite(diff)
                and diff >= 0
                and type(same) is bool
                and (left != right or (diff == 0 and same)),
                "endpoint consistency",
            )
        lookup[key] = a
    return lookup


def controls(records, stock, v84, observed):
    tab = index(records, True)
    clean = index(stock, False)
    for k, row in clean.items():
        need(
            encode(row)
            == encode(
                {r: v for r, v in tab[k].items() if r not in ("states", "changed")}
            ),
            "reader drift",
        )
    for seed in SEEDS:
        for wave, mode in (("copy2", "joint"), ("tail2", "serial")):
            ends = clean[seed, wave, mode, 7]["ends"]
            for i in range(2):
                previous = [
                    a
                    for a in observed
                    if (a["seed"], a["wave"], a["step"]) == (seed, wave, i)
                ]
                need(
                    len(previous) == 1
                    and previous[0]["logits"]
                    == [ends[0]["first"][2 + i], ends[0]["second"][i]],
                    "V84 anchor",
                )
                if wave == "copy2":
                    twin = [
                        r
                        for r in v84
                        if r["condition"] == "prompt"
                        and (r["seed"], r["step"]) == (seed, i)
                    ]
                    need(
                        len(twin) == 2
                        and all(
                            r["points"]["logits"]["sha256"] == ends[1]["first"][2 + i]
                            for r in twin
                        ),
                        "V84 prompt control",
                    )
    return tab


def assignment(row, length, paired, enabled):
    raw = bytes.fromhex(row["ids"])
    need(len(raw) == length * 8 * (1 + int(paired)), "assignment length")
    ids = np.frombuffer(raw, dtype="u1").reshape(-1, 8)
    stages = row["first"]
    need(
        set(stages) == set(obs.CHECKS)
        and all(fingerprint(x) for x in stages.values())
        and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
        and sha(ids[:length].astype("<i4").tobytes()) == stages["topk"],
        "IDs disagree with topk",
    )
    counts = np.bincount(ids.ravel(), minlength=256)
    targets = np.where((counts >= 8) & enabled, counts, -counts).tolist()
    need(encode(row["dispatch"]) == encode(targets), "dispatch drift")
    return ids[:length], counts


def predict(ids, a, b, enabled, threshold):
    return ((a[ids] >= threshold) != (b[ids] >= threshold)) & enabled


def layer_scores(ids, a, b, enabled, bits):
    forecasts = {str(t): predict(ids, a, b, enabled, t) for t in THRESHOLDS}
    actual = np.unpackbits(
        np.frombuffer(bytes.fromhex(bits), dtype="u1"), bitorder="little"
    )
    need(actual.size == ids.size, "wrong rank mask")
    actual = actual.reshape(ids.shape).astype(bool)
    main = forecasts["8"]
    return {
        "positions": int(actual.size),
        "changed": int(actual.sum()),
        "predicted": int(main.sum()),
        "missed": int((actual & ~main).sum()),
        "spurious": int((main & ~actual).sum()),
        "errors": {k: int(np.count_nonzero(v != actual)) for k, v in forecasts.items()},
    }


def evaluate(key, row):
    _seed, wave, mode, mask = key
    paired = mode == "joint"
    length = 149 if wave == "copy2" else (26 if paired else 55)
    u, v = row["states"]
    for s in (u, v):
        need(
            len(s["layers"]) == 3
            and set(s["edge"]) == set(obs.BOUNDARY + obs.CACHE)
            and all(fingerprint(a) for a in s["edge"].values()),
            "invalid boundary",
        )
    edge = [k for k in obs.BOUNDARY + obs.CACHE if u["edge"][k] != v["edge"][k]]
    result = [a != b for a, b in zip(*(e["first"] for e in row["ends"]), strict=True)]
    eligible = True
    diffs = []
    scores = []
    for b, (a, c, bits) in enumerate(
        zip(u["layers"], v["layers"], row["changed"], strict=True)
    ):
        enabled = bool(mask & (1 << b))
        left, n = assignment(a, length, paired, enabled)
        right, m = assignment(c, length, paired, enabled)
        changed = [k for k in obs.CHECKS if a["first"][k] != c["first"][k]]
        need(
            len(bits) == 2 * length and bool(int(bits, 16)) == ("down" in changed),
            "down digest mismatch",
        )
        eligible &= np.array_equal(left, right) and not any(
            k in changed for k in obs.CHECKS[:-2]
        )
        if eligible and paired:
            scores.append(layer_scores(left, n, m, enabled, bits))
        diffs.extend([[b, k] for k in changed])
    loss = len(diffs) + len(edge) + sum(result)
    return {
        "key": list(key),
        "scores": scores,
        "first": diffs[0] if diffs else None,
        "changed_boundaries": edge,
        "cache": [k in edge for k in obs.CACHE],
        "endpoints": result,
        "argmax": row["same_argmax"],
        "max_abs": row["max_abs"],
        "loss": loss,
        "stable": loss == 0,
    }


def combine(group):
    scores = [r for row in group for r in row["scores"]]
    result = {
        k: sum(r[k] for r in scores)
        for k in ("positions", "changed", "predicted", "missed", "spurious")
    }
    errors = {str(t): sum(r["errors"][str(t)] for r in scores) for t in THRESHOLDS}
    result.update(
        errors=errors, always_zero_errors=result["changed"], scored_blocks=len(scores)
    )
    return result
