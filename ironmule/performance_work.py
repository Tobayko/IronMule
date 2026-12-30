"""Shape-dependent work accounting for dense and routed projections and KV attention.

The same workload can be served by a different algorithm. Keep logical work,
a cache scenario and any actual counter readings separate. All sizes are bytes.
"""

from dataclasses import asdict, dataclass

from ._experience_store import encode, sha
from .resource_roofline import Demand, _key, _nat, _require, _text

FORMATS = {
    "F32": (1, 4),
    "F16": (1, 2),
    "BF16": (1, 2),
    "Q8_0": (32, 34),
    "Q4_0": (32, 18),
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
}
OPS = "logical_mac_x2"


def block_bytes(quantization, depth):
    """Include scale and metadata bytes in row storage."""
    _require(
        _text(quantization) and quantization in FORMATS and _nat(depth, 1, 1 << 24)
    )
    width, size = FORMATS[quantization]
    _require(depth % width == 0)
    return depth // width * size


@dataclass(frozen=True, slots=True)
class Batch:
    model: str
    workload: str
    # (number of newly evaluated tokens, KV length before this call, decode)
    requests: tuple[tuple[int, int, bool], ...]

    def __post_init__(self):
        _require(
            _key(self.model)
            and _key(self.workload)
            and type(self.requests) is tuple
            and 0 < len(self.requests) <= 4096
        )
        for q in self.requests:
            _require(type(q) is tuple and len(q) == 3)
            n, kv, decode = q
            _require(
                _nat(n, 1, 1 << 24)
                and _nat(kv, 0, 1 << 30)
                and type(decode) is bool
                and (not decode or n == 1)
            )
        _require(self.tokens <= 1 << 24)

    @property
    def tokens(self):
        return sum(row[0] for row in self.requests)

    def wire(self):
        decode = sum(r[2] for r in self.requests)
        return {
            "model": self.model,
            "workload": self.workload,
            "requests": len(self.requests),
            "prompt_tokens": self.tokens - decode,
            "decode_tokens": decode,
            "phase": "decode"
            if decode == len(self.requests)
            else "joint"
            if decode
            else "prefill",
            "incoming_kv_tokens": sum(x[1] for x in self.requests),
            "lengths": sha(encode(self.requests)),
        }


@dataclass(frozen=True, slots=True)
class Projection:
    """One matrix group sharing an input. Dense is the one-expert case."""

    depth: int
    outputs: int
    matrices: int
    quantization: str
    experts: int = 1
    top_k: int = 1

    def __post_init__(self):
        _require(
            _nat(self.depth, 1, 65536)
            and _nat(self.outputs, 1, 1 << 20)
            and _nat(self.matrices, 1, 16)
            and _nat(self.experts, 1, 65536)
            and _nat(self.top_k, 1, min(self.experts, 256))
        )
        block_bytes(self.quantization, self.depth)

    def profile(self, batch, counts=None):
        """Bounds on the *logical footprint*. No assumption of exact cache reuse."""
        _require(type(batch) is Batch)
        n = batch.tokens
        if self.experts == 1 and counts is None:
            counts = (n,)
        assigns = n * self.top_k
        active = None
        if counts is not None:
            _require(
                type(counts) is tuple
                and len(counts) == self.experts
                and all(_nat(x, 0, n) for x in counts)
                and sum(counts) == assigns
            )
            active = sum(x > 0 for x in counts)
        one = block_bytes(self.quantization, self.depth) * self.outputs * self.matrices
        footprint = self.experts * one
        lo = self.top_k if active is None else active
        hi = min(self.experts, assigns) if active is None else active
        work = 2 * assigns * self.depth * self.outputs * self.matrices
        _require(all(_nat(v, 1) for v in (work, footprint, assigns * one)))
        return {
            "batch": batch.wire(),
            "architecture": asdict(self),
            "routes": sha(encode(counts)) if counts is not None else None,
            "assignments": assigns,
            "active_experts": active,
            "expert_range": [lo, hi],
            "logical_ops": work,
            "weight_bytes": footprint,
            "active_weight_bytes": active * one if active is not None else None,
            "active_bytes_range": [lo * one, hi * one],
            "per_assignment_no_reuse_bytes": assigns * one,
            "resident_required_for_all_bytes": footprint,
            "measured_dram_bytes": None,
        }


@dataclass(frozen=True, slots=True)
class Attention:
    """Causal full-attention layers only. Recurrent or sliding layers are separate."""

    layers: int
    query_heads: int
    kv_heads: int
    head_dim: int
    key_format: str
    value_format: str

    def __post_init__(self):
        _require(
            _nat(self.layers, 1, 8192)
            and _nat(self.query_heads, 1, 65536)
            and _nat(self.kv_heads, 1, self.query_heads)
            and self.query_heads % self.kv_heads == 0
            and _nat(self.head_dim, 1, 65536)
        )
        for kind in (self.key_format, self.value_format):
            block_bytes(kind, self.head_dim)

    def profile(self, batch):
        _require(type(batch) is Batch)
        row = (
            self.layers
            * self.kv_heads
            * sum(
                block_bytes(kind, self.head_dim)
                for kind in (self.key_format, self.value_format)
            )
        )
        positions = sum(
            n * prefix + n * (n + 1) // 2 for n, prefix, _ in batch.requests
        )
        prior = sum(prefix for _, prefix, _ in batch.requests)
        # One ideal read of each previous KV vector, or one per query position
        # under within-head-group sharing. Current rows can be forwarded directly.
        work = 4 * self.layers * self.query_heads * self.head_dim * positions
        _require(_nat(positions * row, 1) and _nat(work, 1))
        return {
            "batch": batch.wire(),
            "architecture": asdict(self),
            "attended_positions": positions,
            "logical_ops": work,
            "write_bytes": batch.tokens * row,
            "prior_once_bytes": prior * row,
            "per_query_read_bytes": positions * row,
            "kv_storage_without_shared_prefix": (prior + batch.tokens) * row,
            "measured_dram_bytes": None,
        }


def scenario(
    scope,
    algorithm,
    *,
    logical_ops,
    weight_reads,
    kv_read,
    kv_write,
    extra_bytes,
    cache_hits,
    cache_traffic,
    link,
    serial_ns,
):
    """An explicit traffic hypothesis, including cache hits in bytes.

    Hits apply only to planned reads. Writes and separately supplied additional
    memory traffic are charged in full. An unknown input prevents a DRAM claim.
    """
    values = (
        weight_reads,
        kv_read,
        kv_write,
        extra_bytes,
        cache_hits,
        cache_traffic,
        link,
        serial_ns,
    )
    _require(all(x is None or _nat(x) for x in values) and _nat(logical_ops, 1))
    if None not in (weight_reads, kv_read, cache_hits):
        _require(cache_hits <= weight_reads + kv_read)
    traffic = None
    if None not in values[:5]:
        traffic = weight_reads + kv_read - cache_hits + kv_write + extra_bytes
    return Demand(
        scope,
        algorithm,
        "conditional",
        OPS,
        logical_ops,
        traffic,
        cache_traffic,
        link,
        serial_ns,
    )
