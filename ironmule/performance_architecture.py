"""Conditional work envelope for a complete heterogeneous MoE block stack.

The storage census covers the model. The cost census covers the listed matrix
and attention operations. Norms, recurrence, dequantization, masks, padding,
activation traffic and runtime scratch are not silently charged as GEMMs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ._experience_store import encode, sha
from .performance_work import Attention, Batch, Projection, block_bytes, scenario
from .resource_roofline import _key, _nat, _require, _text, assess


def storage(p):
    _require(type(p) is Projection)
    return block_bytes(p.quantization, p.depth) * p.outputs * p.matrices * p.experts


@dataclass(frozen=True, slots=True)
class Stack:
    """Static geometry tied to a model digest, independent of the serving GPU."""

    model: str
    context: int
    layers: int
    dense: tuple[tuple[str, int, Projection], ...]
    routed: tuple[tuple[str, Projection], ...]
    attention: Attention
    embedding: Projection
    logits: Projection
    # Covers tensors outside the matrix cost census, including biases.
    other_bytes: int

    def __post_init__(self):
        _require(
            _key(self.model)
            and _nat(self.context, 1, 1 << 30)
            and _nat(self.layers, 1, 8192)
            and type(self.attention) is Attention
            and self.attention.layers <= self.layers
            and type(self.routed) is tuple
            and 0 < len(self.routed) <= 16
            and type(self.dense) is tuple
            and 0 < len(self.dense) <= 128
            and _nat(self.other_bytes)
        )
        for p in (self.embedding, self.logits):
            _require(type(p) is Projection and p.matrices == p.experts == 1)
        _require(
            (self.embedding.depth, self.embedding.outputs)
            == (self.logits.depth, self.logits.outputs)
        )
        names = set()
        for row in self.dense:
            _require(type(row) is tuple and len(row) == 3)
            key, n, p = row
            _require(
                _text(key)
                and key not in names
                and _nat(n, 1, self.layers)
                and type(p) is Projection
                and p.experts == 1
            )
            names.add(key)
        for row in self.routed:
            _require(type(row) is tuple and len(row) == 2)
            key, p = row
            _require(
                _text(key)
                and key not in names
                and type(p) is Projection
                and p.experts > 1
            )
            names.add(key)
        _require(
            len({(p.experts, p.top_k) for _, p in self.routed}) == 1
            and _nat(self.size(), 1)
        )

    def size(self):
        return (
            sum(storage(p) * n for _, n, p in self.dense)
            + sum(storage(p) * self.layers for _, p in self.routed)
            + storage(self.embedding)
            + storage(self.logits)
            + self.other_bytes
        )

    def profile(
        self, batch, *, logit_rows, counts=None, unique_inputs=None, capacity=None
    ):
        """One logical forward call. Route counts are per layer, never pooled.

        Each token has distinct choices within a layer. Missing rows give bounds
        only in those layers. The number of selected output rows is explicit.
        """
        _require(
            type(batch) is Batch
            and batch.model == self.model
            and _nat(logit_rows, 0, batch.tokens)
            and all(n + k <= self.context for n, k, _ in batch.requests)
            and (capacity is None or _nat(capacity, 1))
        )
        if counts is None:
            counts = (None,) * self.layers
        _require(type(counts) is tuple and len(counts) == self.layers)
        p0 = self.routed[0][1]
        nt = batch.tokens
        # The expert ids of gate/up/down must match, even if widths differ.
        lower, upper, known = 0, 0, 0
        for hist in counts:
            if hist is None:
                lower += p0.top_k
                upper += min(nt * p0.top_k, p0.experts)
                continue
            _require(
                type(hist) is tuple
                and len(hist) == p0.experts
                and all(_nat(x, 0, nt) for x in hist)
                and sum(hist) == nt * p0.top_k
            )
            used = sum(x > 0 for x in hist)
            lower += used
            upper += used
            known += 1
        active = [lower, upper]
        max_unique = min(nt, self.embedding.outputs)
        _require(unique_inputs is None or _nat(unique_inputs, 1, max_unique))
        distinct = [1, max_unique] if unique_inputs is None else [unique_inputs] * 2
        pieces = {}
        fixed = 0
        for label, n, p in self.dense:
            size = n * storage(p)
            fixed += size
            pieces[label] = {
                "logical_ops": 2 * nt * n * p.depth * p.outputs * p.matrices,
                "active_bytes": [size, size],
                "no_reuse_bytes": nt * size,
            }
        for label, p in self.routed:
            one = storage(p) // p.experts
            assignments = nt * self.layers * p.top_k
            pieces[label] = {
                "logical_ops": 2 * assignments * p.depth * p.outputs * p.matrices,
                "active_bytes": [one * m for m in active],
                "no_reuse_bytes": assignments * one,
            }
        output = storage(self.logits)
        take = output if logit_rows else 0
        embed = block_bytes(self.embedding.quantization, self.embedding.depth)
        weights = [
            sum(piece["active_bytes"][i] for piece in pieces.values())
            + take
            + embed * distinct[i]
            for i in range(2)
        ]
        no_reuse = (
            sum(piece["no_reuse_bytes"] for piece in pieces.values())
            + nt * embed
            + logit_rows * output
        )
        attention = self.attention.profile(batch)
        logits = 2 * logit_rows * self.logits.depth * self.logits.outputs
        work = (
            sum(piece["logical_ops"] for piece in pieces.values())
            + logits
            + attention["logical_ops"]
        )
        occupied = self.size() + attention["kv_storage_without_shared_prefix"]
        _require(all(_nat(x, 1) for x in (*weights, no_reuse, work, occupied)))
        return {
            "architecture": sha(encode(asdict(self))),
            "input": batch.wire(),
            "logit_rows": logit_rows,
            "model_storage_bytes": self.size(),
            "other_tensor_bytes": self.other_bytes,
            "matrix": pieces,
            "fixed_matrix_bytes": fixed,
            "logit_ops": logits,
            "active_expert_layers": active,
            "measured_layers": known,
            "route_digest": sha(encode(counts)) if known else None,
            "assignments": nt * self.layers * p0.top_k,
            "embedding_rows": distinct,
            "weight_bytes": weights,
            "no_reuse_weight_bytes": no_reuse,
            "logical_ops": work,
            "attention": attention,
            "weights_plus_private_kv_bytes": occupied,
            "exceeds_capacity_without_offload": None
            if capacity is None
            else occupied > capacity,
            "measured_dram_bytes": None,
            "measured_vram_bytes": None,
            "hardware_maximum": False,
        }


def price(
    stack,
    batch,
    *,
    device,
    rates,
    logit_rows,
    counts=None,
    unique_inputs=None,
    capacity=None,
    cache_hits=0,
    cache_traffic=None,
    link=None,
    extra_bytes=0,
    serial_ns=None,
):
    """Compare two route scenarios under one explicit cache assumption.

    A single read of each touched weight and prior KV row and one KV append.
    The two endpoints are not confidence bounds on physical traffic.
    """
    _require(type(stack) is Stack)
    profile = stack.profile(
        batch,
        logit_rows=logit_rows,
        counts=counts,
        unique_inputs=unique_inputs,
        capacity=capacity,
    )
    kv = profile["attention"]
    scope = sha(encode([profile["input"], logit_rows]))
    algorithm = sha(
        encode(
            [
                "active_once",
                profile["architecture"],
                profile["route_digest"],
                profile["embedding_rows"],
                cache_hits,
                cache_traffic,
                link,
                extra_bytes,
                serial_ns,
            ]
        )
    )
    roofs = []
    for weight in profile["weight_bytes"]:
        demand = scenario(
            scope,
            algorithm,
            logical_ops=profile["logical_ops"],
            weight_reads=weight,
            kv_read=kv["prior_once_bytes"],
            kv_write=kv["write_bytes"],
            extra_bytes=extra_bytes,
            cache_hits=cache_hits,
            cache_traffic=cache_traffic,
            link=link,
            serial_ns=serial_ns,
        )
        roofs.append(assess(demand, rates, device=device))
    return {
        "schema": "ironmule.stack-cost/1",
        "profile": profile,
        "conditional_active_once": roofs,
        "assumed_read_hits": cache_hits,
        "assumed_other_bytes": extra_bytes,
        "measured_gain": None,
        "permission": False,
    }
