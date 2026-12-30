"""Synthesize a continuation schedule for two observed Q8_0 projections.

The middle of the reduction may move to another loop. Never change the
order of its FP32 multiply-adds or finalize the eight lanes early. Only
compiled-in integer choices can reach source generation.
"""

import itertools
from dataclasses import asdict, dataclass

from ironmule._experience_store import encode, sha

from . import dream_census339_memory as census
from . import dream_dense349_memory as prior
from . import dream_dense_ir as dense
from .dream_match import need

SHAPES = ((128, 2048, 4), (64, 4096, 3))
REQUIRES = dense.REQUIRES


@dataclass(frozen=True)
class Plan:
    pairs: int
    preload: bool
    continued: bool

    def __post_init__(self):
        need(
            type(self.pairs) is int
            and self.pairs in (2, 4)
            and type(self.preload) is bool
            and type(self.continued) is bool,
            "unsupported Q8 reduction",
        )

    @property
    def shape(self):
        return dense.Program(self.pairs, 12 // self.pairs, True, False, self.preload)

    @property
    def name(self):
        return "stripe_" + sha(encode(asdict(self)))[:16]

    def footprint(self, k):
        need(type(k) is int and k in (64, 128), "unsupported depth")
        depth = 16 if self.continued else k
        size = self.shape.footprint() * depth // 64
        # Model only hot payload. Capacity and cache hits are separate claims.
        carry = self.window_tiles * 12 * 64 if self.continued else 0
        return {
            "depth": depth,
            "payload_bytes": size,
            "partial_bytes": carry,
            "sum_bytes": size + carry,
            "extra_bytes_per_output_pair": (k // depth - 1) * 128,
        }

    @property
    def window_tiles(self):
        if not self.continued:
            return 1
        # Keep a few neighbouring strips. Estimate half of a 32 KiB cache
        # shared by the two assigned logical CPUs, with at most six tiles.
        payload = self.shape.footprint() // 4
        tiles = min(6, (16384 - payload) // (12 * 64))
        need(tiles >= 1, "no room for a continuation")
        return tiles


def universe():
    return tuple(
        Plan(*args) for args in itertools.product((2, 4), (True, False), (False, True))
    )


def propose(census_report, matrix, decision, topology):
    """Use only the old isolated study and the independent profile."""
    for doc, pin in (
        (census_report, census.PINS["attest338.json"]),
        (matrix, prior.PINS["scores342.json"]),
        (decision, prior.PINS["route343.json"]),
    ):
        need(sha(encode(doc) + b"\n") == pin, "unknown basis")
    need(
        REQUIRES <= set(topology["features"])
        and topology["target"] == [0, 1]
        and topology["l1_data"] == {"bytes": 32768, "shared": [0, 1], "ways": 8}
        and topology["l2"] == {"bytes": 1048576, "shared": [0, 1], "ways": 8},
        "unsupported cache or instruction set",
    )
    need(
        decision["program"] == 3
        and not decision["automatic_adoption"]
        and not census_report["g2"],
        "unknown matrix history",
    )
    sources = {}
    for k in ("55", "55_26", "holdout", "all"):
        g = census_report["groups"][k]
        clock = g["wall_ns"]
        values = [g["partition"][f"dense_{32 * d}_{m}"] for d, m, _ in SHAPES]
        need(0 < min(values) and sum(values) < clock, "invalid target")
        sources[k] = {
            "wall_ns": clock,
            "exclusive_ns": values,
            "maximum_if_free": sum(values) / clock,
            "if_half": sum(values) / (2 * clock),
        }
    need(
        min(d["maximum_if_free"] for d in sources.values()) > 0.1,
        "insufficient measured exposure",
    )
    programs = universe()
    return {
        "topology": topology,
        "scope": "isolated_cpu_two_dense_shapes",
        "shapes": [list(x) for x in SHAPES],
        "programs": [asdict(x) for x in programs],
        "footprints": [[x.footprint(d) for d, _, _ in SHAPES] for x in programs],
        "paired": ["output_pairs", "expand_columns", "continue_depth"],
        "anchors": {"1": 3, "5": 7},
        "opportunity": sources,
        "action": "screen",
        "gpu_transfer": None,
        "adopt": False,
        "g2": False,
    }


def _strip(plan):
    p = plan.shape
    # Carry exactly twelve vectors per tile. The original signed correction,
    # lane order, multiplication and final fold are shared with the anchor.
    name, a, b = plan.name, p.pairs, p.columns
    width = b * plan.window_tiles
    template = dense.tile(p)
    start = "for(int l=0;l<K;++l){"
    end = "if(j+0<n){"
    need(template.count(start) == template.count(end) == 1, "unexpected contraction")
    contraction, final = template.split(start)[1].split(end)
    outputs = end + final
    need(outputs.endswith("\n}"), "incomplete finalization")
    indices = list(itertools.product(range(a), range(b)))
    lines = [
        f"static NOINLINE void {name}_stripe(const Left &x,const Data &y,float *c,int base,int first,int n,Times &cost){{",
        "static_assert(K%16==0);",
        f"alignas(64) __m512 partial[{a * width}];",
        "for(int depth=0;depth<K;depth+=16){",
        f"for(int j=first;j<first+{width} && j<n;j+={b}){{",
        f"const int stripe=(j-first)*{a};",
    ]
    for row, col in indices:
        off = col * a + row
        lines.append(
            f"__m512 z{row}_{col}=depth==0?_mm512_setzero_ps():partial[stripe+{off}];"
        )
    lines.append("for(int l=depth;l<depth+16;++l){" + contraction)
    lines.append("if(depth+16==K){")
    lines.append(outputs[:-2])
    lines.append("}else{ ++cost.carry;")
    for row, col in indices:
        off = col * a + row
        lines.append(f"partial[stripe+{off}]=z{row}_{col};")
    lines.append("}}}}")
    return "\n".join(lines)


def emit(plan):
    need(type(plan) is Plan and plan in universe(), "unrecognized reduction")
    p = plan.shape
    root = dense.emit(p)
    tag = int(plan.name.split("_")[1][:8], 16)
    need(tag > 0 and root.count("cost.prepared=mono();") == 1, "missing body tag")
    root = root.replace(
        "cost.prepared=mono();", f"cost.signature={tag}LL;cost.prepared=mono();"
    )
    if not plan.continued:
        return root.replace(p.name, plan.name)
    op = dense.tile(p)
    b = p.columns
    invoke = f"for(int j=0;j<n;j+={b}) {p.name}_tile(x,y,out,i,j,n);"
    launch = f"for(int j=0;j<n;j+={b * plan.window_tiles}) {plan.name}_stripe(x,y,out,i,j,n,cost);"
    need(root.startswith(op) and root.count(invoke) == 1, "missing tile call")
    driver = root[len(op) :].replace(invoke, launch).replace(p.name, plan.name)
    return _strip(plan) + driver
