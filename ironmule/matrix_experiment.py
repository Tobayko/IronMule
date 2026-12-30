"""Finite interventions on measured static matrix layouts. No serving policy.

Counts describe an instruction image. The bank calculation describes a model
of that image. Neither provides elapsed time or authorizes device execution.
"""

from collections import Counter
from itertools import combinations, permutations


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _subsets(items):
    return [s for n in range(len(items) + 1) for s in combinations(items, n)]


def factorial(measures, factors, control):
    """Integer contrasts on a complete binary design.

    Each term is an interaction at the control, in the original metric units.
    Also keep the response to switching one factor in every context. No
    independence assumptions or extrapolation from missing cells.
    """
    _require(
        type(factors) is str
        and 0 < len(factors) <= 6
        and factors.isascii()
        and factors.isalpha()
        and len(set(factors)) == len(factors),
        "factor identifiers",
    )
    names = ["".join(s) or control for s in _subsets(factors)]
    _require(
        type(control) is str
        and control
        and type(measures) is dict
        and len(set(names)) == len(names)
        and set(measures) == set(names),
        "incomplete factorial",
    )
    row = measures[control]
    _require(
        type(row) is dict and row and all(type(k) is str for k in row), "no metrics"
    )
    _require(
        all(
            type(c) is dict
            and c.keys() == row.keys()
            and all(type(x) is int for x in c.values())
            for c in measures.values()
        ),
        "incommensurate responses",
    )
    terms = {control: dict(row)}
    changes = {}
    for case in names[1:]:
        subsets = ["".join(s) or control for s in _subsets(case)]
        terms[case] = {
            k: measures[case][k] - sum(terms[s][k] for s in subsets[:-1]) for k in row
        }
        changes[case] = {}
        for factor in case:
            base = case.replace(factor, "") or control
            changes[case][factor] = {
                k: measures[case][k] - measures[base][k] for k in row
            }
    return {"terms": terms, "conditional": changes}


def _evaluate(pitch, bits):
    # The low CTA index bit still selects one of two adjacent header readers.
    # Roll addresses modulo 32 banks in units of four words. Each store is
    # a distinct 128-byte wavefront of eight 16-byte vectors.
    row = [
        (i & ~7) | sum(((i >> j) & 1) << k for k, j in enumerate(bits))
        for i in range(16)
    ]
    masks = {}
    for k, j in enumerate([*bits, 3, 4, 5, 6]):
        shift = k - j - 1
        masks[shift] = masks.get(shift, 0) | (2 << j)
    groups = []
    for base in range(0, 32, 8):
        for vec in (0, 1):
            counts = Counter(
                (pitch // 4 * row[t // 2] + 2 * (t % 2) + vec) % 8
                for t in range(base, base + 8)
            )
            groups.append(max(counts.values()))
    # Both row and gate+up warps repeat this exact pattern.
    return {
        "bits": list(bits),
        "row_order": row,
        "changed": sum(i != j for i, j in enumerate(row)),
        "terms": [{"mask": m, "shift": s} for s, m in sorted(masks.items())],
        "mask_cost": 2 * len(masks) - 1 + sum(s != 0 for s in masks),
        "peak": max(groups),
        "extra_bank_rounds": 8 * sum(x - 1 for x in groups),
    }


def producers(pitch):
    """Synthesize the ownership of a split float2 row. Return None if blocked."""
    _require(
        type(pitch) is int and 48 <= pitch <= 256 and pitch % 4 == 0, "unaligned row"
    )
    trials = [_evaluate(pitch, p) for p in permutations(range(3))]
    chosen = min(
        trials,
        key=lambda t: (
            t["peak"],
            t["extra_bank_rounds"],
            t["changed"],
            t["mask_cost"],
            t["bits"],
        ),
    )
    return {
        "parent": trials[0],
        "tests": trials,
        "selected": chosen if chosen["peak"] == 1 else None,
    }


def sm86(registers, shared_bytes):
    """Upper bound under the stated static resource assumptions, no grid size."""
    _require(
        type(registers) is int
        and 0 < registers <= 255
        and type(shared_bytes) is int
        and 0 <= shared_bytes <= 101376
        and shared_bytes % 16 == 0,
        "SM86 resources",
    )
    ceiling = min(1536 // 256, 102400 // (shared_bytes + 1024))
    blocks = min(ceiling, 65536 // (256 * ((registers + 7) // 8 * 8)))
    return {
        "threads": 256,
        "modeled_block_limit": blocks,
        "shared_thread_limit": ceiling,
        "next_min_blocks": blocks + 1 if blocks < ceiling else None,
        "next_registers": (65536 // (256 * (blocks + 1)) // 8) * 8
        if blocks < ceiling
        else None,
    }
