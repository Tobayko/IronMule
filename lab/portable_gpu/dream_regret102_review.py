"""Audit out-of-panel choice and prediction without looking ahead in the baseline."""

import math
import struct
from fractions import Fraction
from statistics import mean

from ironmule._experience_store import encode, sha

from . import dream_regret102_study as study
from .dream_match import need

p = study.p
HELD = {
    "plan.json": "e1bbb2e425ef71646069fed0e301259c54430e4b7629340a4b4172aa8b7fb55e",
    "reader.json": "bd9387ab700551e955996a87bc8e4b62b686dca683913305a94f1d4209003105",
    "stock.json": "4cbb25f050caf4a032bf3d39ce4b89970e84500482df160285cb785c9c6ae78e",
}


def ucb(history):
    visits = [[x for arm, x in history if arm == i] for i in range(3)]

    def score(i):
        if not visits[i]:
            return math.inf
        return float(mean(visits[i])) + math.sqrt(
            2 * math.log(len(history)) / len(visits[i])
        )

    return max(range(3), key=score)


def score(held, fit, method):
    rules = {
        "dream": fit["selected"]["regret"],
        "error": fit["selected"]["error"],
        "layer": "layer",
        "content": "content",
    }
    need(method in (*rules, "grid", "uniform", "ucb"), "invalid method")
    forecasts = fit["forecasts"].get(rules.get(method))
    actions, history, gaps, errors = [], [], [], []
    hits = Fraction()

    def grouped(values):
        groups = {}
        for (_, key, _, _), x in zip(held, values, strict=True):
            groups.setdefault(key, []).append(x)
        need(len(groups) == 8, "wrong paired budget")
        return [mean(v) for v in groups.values()]

    for i, (_, _, _, outcome) in enumerate(held):
        if forecasts is not None:
            pred = tuple(map(Fraction, forecasts[i]))
            picks = [study.training.choice(pred)]
            errors.append(study.training.loss(outcome, pred)["error"])
        elif method == "ucb":
            picks = [ucb(history)]
        else:
            picks = [i % 3] if method == "grid" else [0, 1, 2]
        actions.append(picks)
        if len(picks) == 1:
            history.append((picks[0], outcome[picks[0]]))
        gaps.append(max(outcome) - mean(outcome[k] for k in picks))
        hits += Fraction(sum(outcome[k] == max(outcome) for k in picks), len(picks))
    pairs = grouped(gaps)
    return {
        "picks": actions,
        "gaps": list(map(str, gaps)),
        "pairs": list(map(str, pairs)),
        "gap": str(mean(gaps)),
        "pair_gap": str(mean(pairs)),
        "hits": str(hits),
        "mae": str(mean(errors)) if errors else None,
        "pair_mae": str(mean(grouped(errors))) if errors else None,
    }


def records(blobs, prefix=""):
    rows = []
    for case, layers in study.parent.study.streams(
        blobs[prefix + "reader.json"], blobs[prefix + "stock.json"]
    ):
        for i, ids in enumerate(layers):
            rows.append(study.parent.review.host.packet(case, i, ids))
    need(len(rows) == 30, "missing route")
    return rows


def packets(blobs):
    rows = records(blobs)
    chosen = [rows[i] for i in (0, 18, 21)]
    need([v[1]["n"] for v in chosen] == [298, 55, 26], "wrong holdout order")
    return b"".join(v[0] for v in chosen)


def audit(blobs):
    need(
        {k: sha(v) for k, v in blobs.items()} == {**study.PINS, **HELD}, "unbound study"
    )
    fixed = study.proof.training_history._json(blobs["plan.json"])
    train = tuple(study.panel(blobs, k) for k in ("train-", "prior-"))
    fit = study.fit(train)
    need(
        encode(fit) == encode(fixed["fit"])
        and fixed["pins"] == study.PINS
        and fixed["prior"] == study.PARENT
        and fixed["calls_per_rule"] == 70
        and not fixed["device"]
        and all(fixed[k] is False for k in p.plan.DENY),
        "forecast drift",
    )
    held = study.panel(blobs, "")
    rows = [row for _, row, _ in records(blobs)]
    routes = {r["routes"] for r in rows}
    for prefix in ("train-", "prior-"):
        routes.update(v[1]["routes"] for v in records(blobs, prefix))
    need(len(routes) == 90, "repeated projection")
    assessed = {
        m: score(held, fit, m)
        for m in ("dream", "error", "layer", "content", "grid", "ucb", "uniform")
    }
    return dict(
        rows=rows,
        assessment=assessed,
        fit=fit,
        queries=70,
        pairs=8,
        packets=sha(packets(blobs)),
        device=False,
        **p.plan.DENY,
    )


def confirm(report, independent):
    s = report["fit"]
    cv = {m: {"mae": v["error"], "regret": v["regret"]} for m, v in s["scores"].items()}
    training = independent["train"]
    need(
        encode(cv) == encode(training["cv"])
        and training["decision"] == s["selected"]["regret"]
        and training["error"] == s["selected"]["error"]
        and encode(s["forecasts"]) == encode(independent["prognose"])
        and all(
            encode(report[k]) == encode(independent[k]) for k in ("assessment", "rows")
        ),
        "independent review disagreement",
    )


def host_bytes(packet):
    """Sum exact row tags. Rotation wraps when the original expert is 255."""
    need(type(packet) is bytes and len(packet) == 31140, "malformed oracle packet")
    receipt = bytearray()
    cursor = 0
    for n in (298, 55, 26):
        c, j = 8 * n, 16 if n == 298 else 8
        need(struct.unpack_from("<i", packet, cursor) == (n,), "malformed input")
        experts = packet[cursor + 4 : cursor + 4 + c]
        cursor += 4 + 5 * c + 16 * (256 + c // j)
        for change in range(8):
            extra = {3: c - 256 * experts.count(255), 5: 2 * c, 6: 3 * c}.get(change, 0)
            expected = (
                2048 * (2048 * (c * (c - 1) // 2 + 33 * c) + 257 * c + extra)
                + c * 2048 * 2047 // 2
            )
            receipt.extend(struct.pack("<4iQ", n, change, c * 2048, j, expected))
    need(cursor == len(packet), "malformed oracle packet")
    return bytes(receipt)
