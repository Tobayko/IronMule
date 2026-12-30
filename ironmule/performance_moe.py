"""Conditional MoE load estimates from complete top-k routing observations.

The width of a physical projection tile need not match batch size. Estimate
the number of different weights and occupied tiles separately. Dependence
among experts of one token is allowed. Independence across tokens with
constant marginal probabilities is a falsifiable assumption, never a counter.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import expm1, fsum, log1p

from ._experience_store import encode, sha
from .performance_work import Batch, Projection, block_bytes
from .resource_roofline import _key, _nat, _require

VERSION = "ironmule.expert-demand/1"


def _product(a, b):
    # Distribution of the sum modulo the tile width.
    n = len(a)
    return tuple(fsum(x * b[i - j] for j, x in enumerate(a)) for i in range(n))


def _occupancy(count, total, tokens, width):
    """E[1(X>0)], E[ceil(X / width)] for a binomial token count X.

    Track the distribution of X mod width by binary powering. No tail
    truncation, factorial, simulation, cancellation of near-unit CDFs or
    arrays proportional to the prompt length.
    """
    if count == 0:
        return 0.0, 0.0
    if count == total:
        return 1.0, float(-(-tokens // width))
    p = count / total
    active = -expm1(tokens * log1p(-p))
    if width == 1:
        return active, p * tokens
    if tokens <= width:
        return active, active
    values = (1.0,) + (0.0,) * (width - 1)
    factor = (1 - p, p) + (0.0,) * (width - 2)
    power = tokens
    while power:
        if power & 1:
            values = _product(values, factor)
        power >>= 1
        if power:
            factor = _product(factor, factor)
    norm = fsum(values)
    _require(0.9999999 <= norm <= 1.0000001)
    unused = fsum((-i % width) * q for i, q in enumerate(values)) / norm
    return active, (p * tokens + unused) / width


@dataclass(frozen=True, slots=True)
class Marginals:
    model: str
    device: str
    layer: int
    phase: str
    examples: tuple[str, ...]
    tokens: int
    counts: tuple[int, ...]
    top_k: int

    def __post_init__(self):
        _require(
            _key(self.model)
            and _key(self.device)
            and _nat(self.layer, 0, 4095)
            and self.phase in ("prefill", "decode", "joint")
            and type(self.phase) is str
        )
        _require(
            type(self.examples) is tuple
            and 1 <= len(self.examples) <= 4096
            and all(_key(k) for k in self.examples)
            and len(set(self.examples)) == len(self.examples)
        )
        _require(
            _nat(self.tokens, len(self.examples), 1 << 36)
            and type(self.counts) is tuple
            and 2 <= len(self.counts) <= 4096
            and _nat(self.top_k, 1, min(len(self.counts), 256))
            and all(_nat(c, 0, self.tokens) for c in self.counts)
            and sum(self.counts) == self.tokens * self.top_k
        )

    def wire(self):
        return [
            self.model,
            self.device,
            self.layer,
            self.phase,
            self.examples,
            self.tokens,
            self.counts,
            self.top_k,
        ]


def learn(device, projection, layer, rows):
    """Every example is one (Batch, histogram) for one well-identified layer."""
    _require(
        type(projection) is Projection
        and 2 <= projection.experts <= 4096
        and type(rows) is tuple
        and 1 <= len(rows) <= 4096
    )
    labels = []
    seen = set()
    counts = [0] * projection.experts
    total = 0
    for row in rows:
        _require(type(row) is tuple and len(row) == 2)
        batch, histogram = row
        _require(type(histogram) is tuple and type(batch) is Batch)
        document = projection.profile(batch, histogram)
        seen.add((batch.model, document["batch"]["phase"]))
        labels.append(batch.workload)
        total += batch.tokens
        for i, k in enumerate(histogram):
            counts[i] += k
    _require(len(seen) == 1)
    model, phase = seen.pop()
    return Marginals(
        model,
        device,
        layer,
        phase,
        tuple(labels),
        total,
        tuple(counts),
        projection.top_k,
    )


def estimate(batch, projection, width, *, device, prior=None):
    """Never infer physical reads or qualification from a fitted distribution."""
    _require(
        type(batch) is Batch
        and type(projection) is Projection
        and _key(device)
        and 2 <= projection.experts <= 4096
        and _nat(width, 1, 16)
    )
    info = projection.profile(batch)
    n = batch.tokens
    k = projection.top_k
    groups = projection.experts
    if prior is None:
        distribution = {k: groups}
        total = groups
    else:
        _require(
            type(prior) is Marginals
            and prior.model == batch.model
            and prior.phase == info["batch"]["phase"]
            and batch.workload not in prior.examples
            and prior.top_k == k
            and len(prior.counts) == groups
        )
        distribution = Counter(prior.counts)
        total = prior.tokens
    data = [
        (freq, *_occupancy(count, total, n, width))
        for count, freq in sorted(distribution.items())
    ]
    active = fsum(f * x for f, x, _ in data)
    tiles = fsum(f * y for f, _, y in data)
    assignments = n * k
    most = min(groups, assignments)
    upper = min(groups * (-(-n // width)), most + (assignments - most) // width)
    lower = -(-assignments // width)
    _require(
        k - 1e-7 <= active <= most + 1e-7
        and max(lower, active) - 1e-7 <= tiles <= upper + 1e-7
    )
    one = (
        block_bytes(projection.quantization, projection.depth)
        * projection.outputs
        * projection.matrices
    )
    return {
        "schema": VERSION,
        "device": device,
        "shape": info,
        "width": width,
        "prior": sha(encode(prior.wire())) if prior else None,
        "foreign_device": prior is not None and prior.device != device,
        "assumption": "stationary_marginals_independent_tokens",
        "expected_active": active,
        "expected_tiles": tiles,
        "tile_bounds": [lower, upper],
        "expected_active_bytes": active * one,
        "bytes_if_read_once_per_tile": tiles * one,
        "estimated_useful_slot_fraction": assignments / (tiles * width),
        "measured_device_bytes": None,
        "performance_gain": None,
        "permission": False,
    }
