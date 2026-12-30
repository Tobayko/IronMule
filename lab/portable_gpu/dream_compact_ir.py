"""Synthesize a register-only weight expansion for a measured CPU operator.

The unaltered FP32 accumulation order is part of the type of this problem.
A four-row slab can use a mixture of rectangular tile shapes. A width may
end with one unwritten lane, never with a read beyond the last input.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product

from ironmule._experience_store import encode, sha

from . import dream_slab_ir as prior
from .dream_match import need

SHAPES = prior.SHAPES
TARGET = "dense_4096_2048"
PARENT = "2aece30ff65461b34d8591b1b6405a7a68fa9157b857d279e92b3f1042c7c66b"
MAX_PAIRS = 160


@dataclass(frozen=True)
class Kernel:
    rows: int
    pairs: int

    def __post_init__(self):
        need(
            type(self.rows) is type(self.pairs) is int
            and self.rows in (2, 4)
            and 1 <= self.pairs <= 8
            and self.slots <= 32,
            "unsafe live rectangle",
        )

    @property
    def slots(self):
        # Accumulators, one weight vector and one scale per row. Allow
        # two broadcasts, one offset and four scratch values. This is a
        # liveness model, not an assurance of a spill-free allocation.
        return self.rows * (self.pairs + 2) + 7

    @property
    def opcode(self):
        return 16 * self.rows + self.pairs

    @property
    def calls(self):
        return 4 // self.rows


# Choose the longest vertical reuse available at each column width.
TILES = tuple(Kernel(4 if n <= 4 else 2, n) for n in range(1, 9))


@dataclass(frozen=True)
class Program:
    stage_weights: bool
    cache_offset: bool
    wide: bool

    def __post_init__(self):
        need(
            all(type(v) is bool for v in asdict(self).values()),
            "invalid compact policy",
        )

    @property
    def name(self):
        return "cpw_" + sha(encode(["compact", asdict(self)]))[:16]

    def price(self, kernel):
        """Uncalibrated byte proxies per step, with an explicit tail penalty."""
        need(type(kernel) is Kernel and kernel in TILES, "unknown tile")
        a = 4 * (36 if self.stage_weights else 34)
        b = kernel.pairs * kernel.calls * (136 if self.cache_offset else 72)
        penalty = kernel.calls * (24 + 20 * max(0, 12 - kernel.rows * kernel.pairs))
        return (12 * a + b if self.wide else a + 3 * b) + penalty

    def footprint(self, n, k):
        need(type(k) is int and k in (64, 128), "unknown depth")
        tiles = cover(self, n)
        pairs = (n + 1) // 2
        # Logical streams and active buffers per worker. No credit for
        # cache hits. Static allocations in the shared test library are
        # identical and separately reported.
        size = 136 if self.cache_offset else 72
        groups = sum(t.calls for t in tiles)
        return {
            "padded_columns": 2 * pairs - n,
            "tile_calls_per_four_rows": groups,
            "weight_workspace": 144 * k if self.stage_weights else 0,
            "activation_workspace": size * k * pairs,
            "weight_stream_per_four_rows": 4
            * k
            * (34 + len(tiles) * 36 if self.stage_weights else len(tiles) * 34),
            "activation_stream_per_four_rows": k
            * size
            * sum(t.pairs * t.calls for t in tiles),
            "expanded_weights_stored": 0,
            "estimated_only": True,
        }


def universe():
    return tuple(Program(*choices) for choices in product((False, True), repeat=3))


def signature(p):
    need(type(p) is Program and p in universe(), "invalid expression")
    return int(p.name[4:12], 16)


@lru_cache(maxsize=8)
def plans(p):
    need(type(p) is Program and p in universe(), "unknown plan")
    table = [(0, ())]
    for n in range(1, MAX_PAIRS + 1):
        possible = []
        for tile in TILES:
            if tile.pairs <= n:
                fee, suffix = table[n - tile.pairs]
                possible.append((fee + p.price(tile), (tile, *suffix)))
        best = min(
            possible, key=lambda x: (x[0], len(x[1]), tuple(-i.pairs for i in x[1]))
        )
        need(sum(t.pairs for t in best[1]) == n, "invalid cover")
        table.append(best)
    return tuple(path for _, path in table)


def cover(p, n):
    need(type(n) is int and 2 <= n <= 2 * MAX_PAIRS, "bad column count")
    return plans(p)[(n + 1) // 2]


def codebook(p):
    return [0] + [v[0].opcode for v in plans(p)[1:]]


def propose(parent, topology):
    """Stop unless both preselected questions from the prior stage agree."""
    need(
        sha(encode(parent)) == PARENT
        and parent["advisory_only"] is True
        and parent["next"] == "pause"
        and parent["training_labels"] == 0
        and parent["device_execution"] is False,
        "unbound operator study",
    )
    report = parent["report"]
    supported = report["targets_for_isolated_study"]
    if supported != {"pooled": TARGET, "55+55": TARGET}:
        return {"action": "pause", "reason": "unconfirmed_cost"}
    if not (
        topology.get("target") == [0, 1]
        and prior.REQUIRES <= set(topology.get("features", ()))
        and all(
            topology.get(name, {}).get("bytes") == size
            and topology[name].get("shared") == [0, 1]
            for name, size in (("l1_data", 32768), ("l2", 1048576))
        )
    ):
        return {"action": "pause", "reason": "remeasure_this_machine"}
    data = {}
    for view in supported:
        for mode, group in report["views"][view]["evidence"].items():
            e = group["heldout"]
            need(
                e["family"] == TARGET
                and e["rank"] <= 3
                and e["observed_ns"] > 0
                and not e["can_promote"]
                and e["measured_speedup"] is None,
                "invalid exposure",
            )
            data[view + "." + mode] = {
                k: e[k] for k in ("observed_ns", "wall_ns", "share", "delivery")
            }
    options = universe()
    books = [codebook(p) for p in options]
    need(
        len({tuple(x) for x in books}) >= 2 and len({p.name for p in options}) == 8,
        "degenerate factor",
    )
    return {
        "scope": "unreplicated_weight_bank",
        "action": "screen",
        "ancestor": PARENT,
        "programs": [asdict(p) for p in options],
        "signatures": [signature(p) for p in options],
        "shapes": [list(s) for s in SHAPES],
        "primary": TARGET,
        "transfer_only": "dense_2048_4096",
        "first_tile": books,
        "inputs": topology,
        "opportunity": data,
        "previous_weight_workspace": 132 * 4 * 128,
        "example_110": [p.footprint(110, 128) for p in options],
        "assumption": "unsigned_weights_signed_columns_with_exact_VNNI_correction",
        "prices_are_measured": False,
        "gpu_transfer": None,
        "adopt": False,
        "g2": False,
    }
