"""Frozen shape-only predictions of the Q4_K J=8 projection clock.

The CPU prior is an extrapolation from three routing layers. A token position
is one routing opportunity, with no attempt to reconstruct requests or KV
from the concatenated CPU inputs. Actual GPU routes were never recorded.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite
from statistics import median

from ironmule import expert_profile
from ironmule import performance_moe as routes
from ironmule._experience_store import encode, sha
from ironmule.resource_roofline import _key, _nat, _require

from . import dream_performance684 as markers
from . import dream_performance_qwen as qwen

PLAN = "c9513196beb30d0442ad41725072e0774bab5fa390f248867da98e756827bcf8"
WARM = 44021
HELD = 44117
NOVEL = (55, 110)
EXCERPT = sha(encode(["cpu_control_four_blocks", qwen.MODEL]))
PROJECTION = markers.PROJECTION
CHANNELS = ("tokens", "active", "uniform_active", "tiles", "uniform_tiles")
PRIMARY = "tiles"
GOALS = ("active", "tiles")
ROUTE_POLICIES = ("learned", "uniform", "maximal", "nearest")
NEGATIVE = {
    "approval": False,
    "service": False,
    "permission": False,
    "savings": None,
    "device_trials": 0,
}


def batch(tokens, source):
    return routes.Batch(qwen.MODEL, source, ((tokens, 0, False),))


def fit_routes(blob, digest):
    source, rows = expert_profile._read(blob, digest)
    layers = [[] for _ in range(3)]
    archive = []
    excluded = []
    for _, key, repeat, layer, width, counts in rows:
        _require(0 <= layer < 3 and not repeat and width == 8)
        n = sum(counts) // 8
        if n in NOVEL:
            excluded.append([key, layer])
            continue
        layers[layer].append((batch(n, key), counts))
        archive.append(
            (key, layer, n, sum(x > 0 for x in counts), sum(-(-x // 8) for x in counts))
        )
    _require(len({tuple(b.workload for b, _ in layer) for layer in layers}) == 1)
    priors = tuple(
        routes.learn(EXCERPT, PROJECTION, i, tuple(xs)) for i, xs in enumerate(layers)
    )
    return (
        priors,
        archive,
        {
            "history": digest,
            "census": source,
            "excluded": excluded,
            "samples": len(archive),
            "priors": sha(encode([x.wire() for x in priors])),
            "included": sha(encode(archive)),
            **NEGATIVE,
        },
    )


def _nearest(points, n):
    distance = min(abs(x - n) for x, y in points)
    selected = [v for x, v in points if abs(x - n) == distance]
    return fsum(selected) / len(selected)


def project(priors, archive, n, source, device):
    _require(
        _nat(n, 2, 256)
        and _key(device)
        and _key(source)
        and type(priors) is tuple
        and tuple(x.layer for x in priors) == (0, 1, 2)
    )
    b = batch(n, source)
    flat = routes.estimate(b, PROJECTION, 8, device=device)

    def row(x, group):
        detail = routes.estimate(b, PROJECTION, 8, device=device, prior=x)
        options = {
            "learned": [detail["expected_active"], detail["expected_tiles"]],
            "uniform": [flat["expected_active"], flat["expected_tiles"]],
            "maximal": [flat["shape"]["expert_range"][1], flat["tile_bounds"][1]],
            "nearest": [
                max(lo, min(hi, _nearest([(a[2], a[i]) for a in group], n)))
                for i, (lo, hi) in enumerate(
                    (flat["shape"]["expert_range"], flat["tile_bounds"]), 3
                )
            ],
        }
        return {
            "predictions": options,
            "source": sha(encode(detail)),
            "foreign": detail["foreign_device"],
        }

    rows = [row(p, [r for r in archive if r[1] == p.layer]) for p in priors]
    features = {"tokens": n}
    for model, prefix in (("learned", ""), ("uniform", "uniform_")):
        for i, k in enumerate(GOALS):
            features[prefix + k] = fsum(v["predictions"][model][i] for v in rows) / 3
    return {
        "features": features,
        "by_layer": rows,
        "logical_ops": flat["shape"]["logical_ops"] * 39,
        "pair_bytes": flat["shape"]["weight_bytes"] // 256,
        "prior_source": EXCERPT,
        "device": device,
        "scope": source,
        "active_assumption": "three_layer_average",
        "physical_bytes": None,
        **NEGATIVE,
    }


@dataclass(frozen=True, slots=True)
class Marker:
    key: str
    seed: int
    tokens: int
    logits: int
    device: str
    protocol: str

    def __post_init__(self):
        _require(
            all(_key(k) for k in (self.key, self.device, self.protocol))
            and _nat(self.seed)
            and self.seed in (WARM, HELD)
            and _nat(self.tokens, 2, 256)
            and _nat(self.logits, 1, 2)
            and self.tokens % self.logits == 0
        )

    @property
    def training(self):
        return self.seed == WARM and self.tokens not in NOVEL


def affine(points, *, origin=False):
    """Least squares over the nonnegative quadrant, including its boundary."""
    _require(
        type(points) is tuple
        and len(points) >= 2
        and type(origin) is bool
        and all(
            type(x) in (float, int) and isfinite(x) and 0 < x <= 1e9 and _nat(y, 1)
            for x, y in points
        )
    )
    x0 = fsum(x for x, _ in points) / len(points)
    y0 = fsum(y for _, y in points) / len(points)
    alternatives = [
        (0.0, fsum(x * y for x, y in points) / fsum(x * x for x, _ in points))
    ]
    if not origin:
        alternatives.append((y0, 0.0))
        xx = fsum((x - x0) ** 2 for x, _ in points)
        if xx:
            slope = fsum((x - x0) * (y - y0) for x, y in points) / xx
            base = y0 - slope * x0
            if slope >= 0 and base >= 0:
                alternatives.append((base, slope))
    return min(
        alternatives, key=lambda a: fsum((a[0] + a[1] * x - y) ** 2 for x, y in points)
    )


def predict(markers, times, priors, archive, bandwidth):
    """Input times must coincide exactly with the allowed fitting population."""
    _require(
        type(markers) is tuple
        and len(markers) == 70
        and all(type(m) is Marker for m in markers)
        and len({(m.protocol, m.device) for m in markers}) == 1
        and len({m.key for m in markers}) == 70
        and type(times) is dict
        and set(times) == {m.key for m in markers if m.training}
        and all(_nat(ns, 1) for ns in times.values())
        and _nat(bandwidth, 1)
    )
    _require(
        {m.seed for m in markers} == {WARM, HELD}
        and len(times) == 25
        and sum(m.seed == HELD for m in markers) == 35
        and all(
            sum(m.seed == s and m.tokens == n for m in markers) == v
            for s in (WARM, HELD)
            for n, v in zip(NOVEL, (4, 6))
        )
    )
    by_shape = {}
    for m in markers:
        _require(all(m.key not in prior.examples for prior in priors))
        if m.tokens not in by_shape:
            label = sha(encode([PLAN, m.protocol, m.device, m.tokens]))
            by_shape[m.tokens] = project(priors, archive, m.tokens, label, m.device)

    def points(k):
        return tuple(
            (by_shape[m.tokens]["features"][k], times[m.key])
            for m in markers
            if m.training
        )

    xs = points("tokens")
    models = {k: affine(points(k)) for k in CHANNELS}
    base = affine(xs, origin=True)[1]
    result = {}
    for m in markers:
        doc = by_shape[m.tokens]
        fs = doc["features"]
        values = {k: a + s * fs[k] for k, (a, s) in models.items()}
        values.update(
            nearest_ns=_nearest(xs, m.tokens),
            median_ns=median(times.values()),
            mean_ns=fsum(times.values()) / len(times),
            proportional_ns=base * m.tokens,
            nominal_cold_ns=39 * fs["active"] * doc["pair_bytes"] * 1e9 / bandwidth,
        )
        result[m.key] = {k: round(value) for k, value in values.items()}
    return {
        "shape": {str(k): d for k, d in by_shape.items()},
        "per_token_slope": base,
        "training": sha(encode(times)),
        "fit": {k: list(v) for k, v in models.items()},
        "forecast": result,
        "bandwidth": bandwidth,
        "protocol": markers[0].protocol,
        "device": markers[0].device,
        **NEGATIVE,
    }
