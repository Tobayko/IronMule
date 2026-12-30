"""Find a layout for the packed left operand of fused SM86 Q4_K × DS4.

The search model counts word conflicts for an eight-row ldmatrix
transaction or a single warp-wide scalar access. It cannot rank real
execution time. Independent host replay checks the generated permutation.
"""

import json
from itertools import permutations, product

from ironmule._experience_store import encode, sha

from . import dream_bit272_memory as history
from .dream_match import need

# A is the V110 expanded X path. Hold both slabs of Y fixed throughout.
ARMS = ("expanded", "packed", "separate", "permuted")
HEADER = 8 + 2 * 8 * 36
ROWS = 128
QUADS = 8  # vectors of four 32-bit words in the original Q4_K block
WIDTHS = {"row": 7, "stripe": 2, "half": 1}


def conflicts(addresses):
    """Broadcast reads collapse only if the underlying word is identical."""
    used = [set() for _ in range(32)]
    for address in addresses:
        used[address % 32].add(address)
    return max(map(len, used))


def permutation(masks):
    """Synthesize the three vector-index bits as XORs of selected row bits."""
    return [
        sum(((row & m).bit_count() & 1) << b for b, m in enumerate(masks))
        for row in range(8)
    ]


def matrix_maps():
    # The eight lanes of one copy already address different vectors of
    # a single row. The load instead fixes a vector and varies the row.
    # Row XOR commutes with the fixed vector, so zero suffices for search.
    for masks in product(range(8), repeat=3):
        lookup = permutation(masks)
        if len(set(lookup)) != 8:
            continue
        need(
            conflicts(
                32 * i + 4 * v + t for i, v in enumerate(lookup) for t in range(4)
            )
            == 1,
            "bank conflict",
        )
        extra = sum(m.bit_count() for m in masks) - 3
        shifted = sum(m != 1 << b for b, m in enumerate(masks))
        yield (extra, shifted, masks), lookup


def coefficient(order, row, group):
    values = {"row": row, "stripe": group & 3, "half": group >> 2}
    acc = 0
    for part in order:
        acc = (acc << WIDTHS[part]) | values[part]
    return acc


def coefficient_maps():
    for order in permutations(WIDTHS):
        # The producer places four coefficients per lane. Consumers
        # read one word shared between four neighbouring lanes.
        writes = max(
            conflicts(
                coefficient(order, 16 * w + t // 2, 4 * (t % 2) + i) for t in range(32)
            )
            for w in range(8)
            for i in range(4)
        )
        reads = max(
            conflicts(coefficient(order, 16 * w + 8 * h + t // 4, g) for t in range(32))
            for w in range(8)
            for h in range(2)
            for g in range(8)
        )
        span = max(
            abs(
                coefficient(order, t // 2, 4 * (t % 2))
                - coefficient(order, (t + 1) // 2, 4 * ((t + 1) % 2))
            )
            for t in range(31)
        )
        yield (max(writes, reads), span, order), [writes, reads]


def lower():
    routes = list(matrix_maps())
    scales = list(coefficient_maps())
    (_, _, masks), vector = min(routes)
    (degree, _, order), bank = min(scales)
    need(degree == 1 and len(routes) == 168 and len(scales) == 6, "unsupported search")
    return {
        "vector_expressions": 8**3,
        "bijective_expressions": len(routes),
        "xor_masks": list(masks),
        "xor_by_row": vector,
        "coefficient_permutations": len(scales),
        "coefficient_order": list(order),
        "coefficient_conflicts": bank,
    }


def layout(arm):
    need(type(arm) is str and arm in ARMS, "unknown intervention")
    packed = arm != "expanded"
    separate = arm in ARMS[2:]
    permuted = arm == ARMS[-1]
    chunks = 8 if packed else 16
    # Nonpermuted rows retain one extra vector to stagger ldmatrix.
    stride = 4 * (chunks + int(not permuted)) + (0 if separate else 8)
    shared = 4 * (HEADER + ROWS * (stride + 8 * int(separate)))
    need(0 < shared <= 41248 and shared % 16 == 0, "unusable memory envelope")
    return {
        "arm": arm,
        "row_stride": stride,
        "shared_bytes": shared,
        "matrix_loads_per_warp_per_block_k": chunks // 2,
        "coefficient_base": ROWS * stride if separate else chunks * 4,
        "matrix_words": ROWS * chunks * 4,
        "packed": packed,
        "separate": separate,
        "permuted": permuted,
    }


def plan(inventory, contrast):
    for raw, tag in (
        (inventory, history.INPUTS["inventory230.json"]),
        (contrast, history.PINS["attest271.json"]),
    ):
        need(type(raw) is bytes and sha(raw) == tag, "unverified observations")
    clocks = json.loads(inventory)["time"]["55+55"]
    observed = json.loads(contrast)
    extra = observed["followup"]["PM_vs_M"]
    ns = clocks["ns"]
    need(
        clocks["markers"] == 12
        and sum(ns.values()) == clocks["span_ns"]
        and ns["q4_matrix"] > ns["q5_matrix"] > 0
        and observed["gpu_ns"] is None
        and observed["adoption"] is False
        and extra["strict"] < extra["any_loss"]
        and extra["cases"] == 72,
        "different control or profiling contract",
    )
    return {
        "design": "retain_nibbles_until_warp_consumption",
        "matrix_source": sha(inventory),
        "cpu_source": sha(contrast),
        "pairing": False,
        "reason": "no reliable incremental CPU benefit, device untested",
        "ceiling_in_marker": {
            "delete_ns": ns["q4_matrix"],
            "span_ns": clocks["span_ns"],
        },
        "device": "sm_86",
        "j": 8,
        "routed_slots": [16, 2048, 8],
        "layouts": [layout(a) for a in ARMS],
        "solver": lower(),
        "target_is_inferred": True,
        "gpu_measurement": None,
        "ttft_bound": None,
        "registration": False,
        "launch_authorized": False,
        "serving_authorized": False,
        "adoption": False,
        "g2": False,
    }


def validate(proposed, inventory, contrast):
    need(encode(proposed) == encode(plan(inventory, contrast)), "changed proposal")
