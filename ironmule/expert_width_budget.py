"""Necessary work for an unpadded Q4_K × Q8 DP4A experiment.

Only charge the explicitly stated algorithm. Never convert instruction
or requested-byte bounds to latency. A kernel sharing a launch with the
original paths must also pay for dispatch and changes in compilation.
"""

from dataclasses import dataclass

DEPTH = 2048
SUBGROUP = 32
PLANES = 2
ROWS = 512
WARPS = 8
GRID = 8
THREADS = WARPS * 32
QB_BYTES = 144
META = 16
BATCH_4 = DEPTH // 256
BATCH_8 = DEPTH // 128
BOUNDARY = 8


def _check(x):
    if not x:
        raise ValueError("unverified reader work")


@dataclass(frozen=True, slots=True)
class Scope:
    width: int

    def __post_init__(self):
        _check(type(self.width) is int and 1 <= self.width <= BOUNDARY)

    def arithmetic(self):
        """One dot, one conversion, two ordered FP32 updates per subgroup.

        Take the most optimistic case of full warp utilisation. This
        deliberately ignores unpack, scale products, addressing, control,
        staging, GLU and stores. It is not a generic GPU lower bound.
        """
        reductions = PLANES * ROWS * (DEPTH // SUBGROUP) * self.width
        _check(reductions % 32 == 0)
        waves = reductions // 32
        return {
            "dp4a": waves * (SUBGROUP // 4),
            "to_float": waves,
            "accumulate": waves * 2,
        }

    def inputs(self):
        """Keep the original grid and descriptor reads. Share each header.

        Each CTA uses different weights, with one full copy of the input
        column. Each sorted output index is loaded once per CTA.
        """
        return {
            "packed_weights": PLANES * ROWS * BATCH_4 * (QB_BYTES - META),
            "weight_headers": PLANES * ROWS * BATCH_4 * META,
            "activation": GRID * self.width * BATCH_8 * QB_BYTES,
            "descriptor": GRID * THREADS * 3 * 4,
            "destination": GRID * self.width * 4,
        }

    def possible(self, price):
        floor = sum(self.arithmetic().values())
        minimum = sum(self.inputs().values())
        _check(
            type(price) is dict
            and all(
                type(price.get(k)) is int and price[k] > 0
                for k in ("global_input", "issued", "global_output")
            )
        )
        _check(
            price["global_output"] == ROWS * 4 * self.width
            and price["global_input"] - minimum == self.inputs()["weight_headers"]
        )
        return {
            "issued": max(0, price["issued"] - floor),
            "global_input": price["global_input"] - minimum,
        }


def screen(histogram, table, combined):
    """Rank the single paths by the most issued work they could remove.

    Exclude empty or paired groups. Their instructions remain in the
    denominator, as does producer work. No implementation is approved.
    """
    _check(
        type(histogram) is tuple
        and len(histogram) == 17
        and all(type(n) is int and n >= 0 for n in histogram)
        and sum(histogram[1:]) > 0
    )
    _check(type(table) is tuple and len(table) == 17 and type(combined) is dict)
    totals = {}
    for metric in ("issued", "global_input"):
        _check(
            all(
                type(row) is dict and type(row.get(metric)) is int and row[metric] > 0
                for row in table
            )
        )
        reader = sum(q * r[metric] for q, r in zip(histogram, table, strict=True))
        _check(type(combined.get(metric)) is int and combined[metric] >= reader)
        totals[metric] = {
            "combined": combined[metric],
            "reader": reader,
            "writer": combined[metric] - reader,
            "idle": histogram[0] * table[0][metric],
        }
    proposals = []
    for w in range(1, BOUNDARY + 1):
        q = histogram[w]
        arm = Scope(w)
        limits = arm.possible(table[w])
        proposals.append(
            {
                "width": w,
                "count": q,
                "arithmetic": arm.arithmetic(),
                "inputs": arm.inputs(),
                "scope": {k: q * table[w][k] for k in totals},
                "upper_change": {k: q * v for k, v in limits.items()},
            }
        )
    order = sorted(
        (row for row in proposals if row["upper_change"]["issued"]),
        key=lambda row: (-row["upper_change"]["issued"], row["width"]),
    )
    return {
        "totals": totals,
        "proposals": proposals,
        "rank": [row["width"] for row in order],
        "latency": None,
        "allow_activation": False,
        "gpu_measurement": False,
    }
