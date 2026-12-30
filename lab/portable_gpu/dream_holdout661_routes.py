"""Independent contiguous-slot partition and disjoint expert count extraction."""

from ironmule import expert_tiles
from ironmule._experience_store import encode, sha

from . import dream_holdout661_verify as scope
from .dream_frontier571_routes import cuts, widths
from .dream_match import need


def histograms(frames, items):
    """Only private, byte-verified routes can introduce new histograms."""
    need(
        len(frames) == len(items) == sum(map(len, scope.WIDTHS)) * 3,
        "incomplete capture",
    )
    cases = []
    pos = 0
    for k, sizes in enumerate(scope.WIDTHS):
        blocks = []
        for n in sizes:
            observed = []
            for layer in range(3):
                key, i, ids, _, _ = items[pos]
                width, stage = frames[pos]
                need(
                    width == n
                    and key == ["forward", pos // 3]
                    and i == layer
                    and sha(ids) == stage["routes"]
                    and len(ids) == 8 * width,
                    "graph binding",
                )
                observed.append(list(expert_tiles.from_ranks(ids)))
                pos += 1
            blocks.append(observed)
        cases.append({"lengths": scope.LENGTHS[k], "blocks": blocks})
    return cases


def _validate(cases):
    need(type(cases) is list and len(cases) == len(scope.WIDTHS), "wrong workload")
    for k, case in enumerate(cases):
        need(
            type(case) is dict
            and set(case) == {"lengths", "blocks"}
            and type(case["blocks"]) is list
            and len(case["blocks"]) == len(scope.WIDTHS[k]),
            "incomplete graph",
        )
        scope.same(case["lengths"], scope.LENGTHS[k])
        scope.same(widths(case["lengths"]), scope.WIDTHS[k])
        for block, n in zip(case["blocks"], scope.WIDTHS[k], strict=True):
            need(
                type(block) is list
                and len(block) == 3
                and all(
                    type(row) is list and expert_tiles.size(tuple(row)) == n
                    for row in block
                ),
                "wrong captured layer",
            )


def bind(cases, frames):
    _validate(cases)
    checks = []
    for ci, case in enumerate(cases):
        for j, (block, part) in enumerate(
            zip(case["blocks"], cuts(case["lengths"]), strict=True)
        ):
            first, stop, depth = part
            for layer, group in enumerate(block):
                n = expert_tiles.size(tuple(group))
                need(n == (stop - first) * depth, "wrong segment")
                checks.append(
                    {
                        "index": len(checks),
                        "call": ci,
                        "segment": j,
                        "span": list(part),
                        "n": n,
                        "layer": layer,
                        "map": sha(encode(group)),
                        "ids": frames[len(checks)][1]["routes"],
                    }
                )
    need(
        len(checks) == len(frames) == 111
        and all(r["n"] == n for r, (n, _) in zip(checks, frames, strict=True)),
        "unaccounted position",
    )
    return checks
