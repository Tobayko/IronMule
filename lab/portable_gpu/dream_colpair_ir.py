"""Synthesize a column-paired Q8_0 contraction on a measured CPU target.

The previous loop assigned a SIMD lane group to a different weight row.
Here the two sides of each 512-bit result carry two input positions.
Different microkernels can share a four-row block. A shortest path covers
every live input pair exactly once, including a possible final singleton.
Prices are a search prior, never an observation or a qualification.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product

from ironmule._experience_store import encode, sha

from . import dream_slab_ir as prior
from .dream_match import need

SHAPES = prior.SHAPES
MAX_PAIRS = 160
GROUP_ROWS = 4


@dataclass(frozen=True, order=True)
class Tile:
    rows: int
    pairs: int

    def __post_init__(self):
        need(
            type(self.rows) is int
            and self.rows in (2, 4)
            and type(self.pairs) is int
            and 1 <= self.pairs <= 7
            and self.registers <= 32,
            "unsupported live vector count",
        )

    @property
    def registers(self):
        # Allow three weight vectors per row, three input vectors and
        # three temporaries, independent of which operand carries a bias.
        return self.rows * (self.pairs + 3) + 6

    @property
    def calls(self):
        return GROUP_ROWS // self.rows

    @property
    def opcode(self):
        return self.rows * 8 + self.pairs


TILES = tuple(Tile(4 if i <= 3 else 2, i) for i in range(1, 8))


@dataclass(frozen=True)
class Program:
    favor_activation: bool
    alternate: bool
    unsigned_weight: bool

    def __post_init__(self):
        need(
            all(
                type(v) is bool
                for v in (self.favor_activation, self.alternate, self.unsigned_weight)
            ),
            "unsupported column pairing",
        )

    @property
    def name(self):
        return "cp_" + sha(encode(["cross", asdict(self)]))[:16]

    def price(self, tile):
        """Price work in four-row groups per depth. Do not model physical cycles."""
        need(type(tile) is Tile and tile in TILES, "unknown microkernel")
        # A long tile reads fewer weights but reuses an input across fewer
        # rows. The two objectives charge these streams differently.
        left = GROUP_ROWS * (68 if self.unsigned_weight else 132)
        right = tile.calls * tile.pairs * (136 if self.unsigned_weight else 72)
        a, b = (1, 4) if self.favor_activation else (4, 1)
        # Penalize very short dependency chains and large epilogues.
        startup = tile.calls * 16
        stall = max(0, 10 - tile.rows * tile.pairs) * tile.calls * 24
        return left * a + right * b + startup + stall

    def payload(self, n, k):
        need(type(k) is int and k in (64, 128), "unknown projection")
        seq = route(self, n)
        left = GROUP_ROWS * (68 if self.unsigned_weight else 132)
        right = 136 if self.unsigned_weight else 72
        return {
            "program": self.name,
            "width": n,
            "depth": k,
            "opcodes": [t.opcode for t in seq],
            "padding": 2 * sum(t.pairs for t in seq) - n,
            "calls": sum(t.calls for t in seq),
            "weight_stream": len(seq) * left * k,
            "activation_stream": sum(t.calls * t.pairs for t in seq) * right * k,
            "max_active_input_bytes": max(t.pairs for t in seq) * right * k,
            "model_price": k * sum(self.price(t) for t in seq),
        }


def universe():
    return tuple(Program(*v) for v in product((False, True), repeat=3))


@lru_cache(maxsize=8)
def programs(key):
    """Integer dynamic program over all exact covers. Largest tiles first on ties."""
    need(type(key) is Program and key in universe(), "unknown policy")
    paths = [(0, ())]
    for width in range(1, MAX_PAIRS + 1):
        choices = []
        for tile in TILES:
            if tile.pairs > width:
                break
            cost, prior_tiles = paths[width - tile.pairs]
            choices.append((cost + key.price(tile), (tile, *prior_tiles)))
        best, sequence = min(choices, key=lambda p: (p[0], len(p[1]), -p[1][0].pairs))
        need(sum(t.pairs for t in sequence) == width, "incomplete panel")
        paths.append((best, sequence))
    return tuple(v for _, v in paths)


def route(key, n):
    need(
        type(key) is Program and type(n) is int and 2 <= n <= 2 * MAX_PAIRS,
        "unrecognized input extent",
    )
    return programs(key)[(n + 1) // 2]


def signature(key):
    need(type(key) is Program and key in universe(), "unsupported program")
    return int(key.name[3:11], 16)


def codebook(key):
    return [0] + [v[0].opcode for v in programs(key)[1:]]


def fingerprint(key, n):
    """Body sequence expected in each worker. Keep the sum exact in int64_t."""
    return sum(
        (offset + 1) * tile.opcode * tile.calls
        for offset, tile in enumerate(route(key, n))
    )


def propose(clock_report, work_report, topology):
    """Match the largest unsolved pair from the earlier dense prefill study."""
    from . import dream_vocab376_memory as history

    for name, value in (
        ("attest367.json", work_report),
        ("attest375.json", clock_report),
    ):
        need(sha(encode(value) + b"\n") == history.PINS[name], "unverified cost report")
    need(type(topology) is dict, "missing CPU")
    need(
        topology["target"] == [0, 1]
        and prior.REQUIRES <= set(topology["features"])
        and topology["l1_data"] == {"bytes": 32768, "shared": [0, 1], "ways": 8}
        and topology["l2"] == {"bytes": 1048576, "shared": [0, 1], "ways": 8},
        "unsupported CPU sharing group",
    )
    cost = work_report["observations"]["363"]["choices"]
    need(not work_report["adopt"] and not clock_report["adopt"], "unexpected migration")
    common = {
        "hardware": topology,
        "adopt": False,
        "gpu_transfer": None,
        "g2": False,
        "inputs": [history.PINS[name] for name in ("attest367.json", "attest375.json")],
        "assumption": "other_observed_time_fixed",
        "earlier_losses": cost,
    }
    if (
        cost["failed"] != cost["blocked_at_fixed_cost"]
        or not cost["failed"]
        or cost["unresolved"]
    ):
        return common | {"action": "pause", "reason": "body_pressure_not_identified"}

    sources = {}
    for key in ("55", "55_26", "four", "eight", "sixteen", "new_lengths", "all"):
        g = clock_report["groups"][key]
        wall = g["wall_ns"]
        values = [g["operator_ns"][f"prefill/dense_{k * 32}_{m}"] for k, m, _ in SHAPES]
        need(0 < min(values) and sum(values) < wall, "unknown prefill pressure")
        sources[key] = {
            "wall_ns": wall,
            "measured_ns": values,
            "if_free": sum(values) / wall,
            "if_half": sum(values) / (2 * wall),
            "earlier_work_fraction": g["last_client_before_fraction"],
        }
    if min(v["if_free"] for v in sources.values()) < 0.10:
        return common | {
            "action": "pause",
            "reason": "low_exposure",
            "opportunity": sources,
        }
    policies = universe()
    need(len(set(map(signature, policies))) == 8, "ambiguous dispatch")
    return common | {
        "action": "screen",
        "scope": "isolated_q8_input_pair",
        "opportunity": sources,
        "shapes": [list(s) for s in SHAPES],
        "programs": [asdict(p) for p in policies],
        "signatures": [signature(p) for p in policies],
        "first_tile": [codebook(p) for p in policies],
        "axis": ["favor_activation", "alternate", "unsigned_weight"],
        "example_110": [[p.payload(110, k) for k, _, _ in SHAPES] for p in policies],
        "prices_are_measured": False,
    }
