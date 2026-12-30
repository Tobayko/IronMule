"""Plan joint Q4_K coefficient reads from one measured static instruction stream.

This solves a bit placement and lane communication problem. It cannot
estimate an execution time from sectors or assign a device reward.
"""

import json
from itertools import permutations

from ironmule._experience_store import encode, sha

from . import dream_bank280 as machine
from . import dream_bit267 as decoder
from . import dream_device291_memory as history
from . import dream_tail262 as audit
from .dream_match import need

PRIOR = "9d6c94aaf33f4d9c8aedf453250fc5aab28ed32f7eec8813bc2f410e098da939"
PLAN = "b058e1544ac9fc8d42f46d9b1b91ec8a883d431af05c18ba1fe0de40284f5c03"
TILES = "2583bb2f978afafc8bbcd9cba40e4cd7c1abbecfaba1bfc93bb2b420ee31f283"
ARMS = ("scalar", "wide", "peer")
SCALAR, WIDE, PEER = ARMS
CONTROL = "packed"


def reference():
    """Independent bit origin of each unpacked coefficient in the GGML layout."""
    result = []
    for k in range(4):
        lo = k % 2 + int(k != 0)
        hi = k // 2
        origin = []
        for pos in range(32):
            byte, bit = divmod(pos, 8)
            if bit < 4:
                origin.append(32 * lo + 8 * byte + bit + 4 * (k & (k // 2)))
            elif bit < 6:
                origin.append(32 * hi + 8 * byte + bit + 2 * (k % 2))
            else:
                origin.append(None)
        result.append(origin)
    return result


def lower(ops):
    """Split a proven 64-bit gather at word boundaries, merge like displacements."""
    terms = [{} for _ in range(4)]
    provenance = [[None] * 32 for _ in terms]
    for field, src, off, mask in ops:
        need(
            all(type(v) is int for v in (field, src, off, mask))
            and field in (0, 1)
            and 0 <= src < 3
            and -31 <= off < 64
            and 0 < mask < 1 << 32,
            "bad lane program",
        )
        for bit in range(32):
            if (mask >> bit) & 1:
                high, dest = divmod(bit + off, 32)
                out = 2 * field + high
                need(high in (0, 1) and provenance[out][dest] is None, "ambiguous bit")
                provenance[out][dest] = 32 * src + bit
                key = (src + 1, dest - bit)
                terms[out][key] = terms[out].get(key, 0) | 1 << dest
    need(provenance == reference(), "changed decoder")
    return [
        [[word, shift, m] for (word, shift), m in sorted(group.items())]
        for group in terms
    ]


def demands(terms):
    """Each lane needs dm and its own four scales and minima."""
    return [
        sorted({0} | {word for idx in (lane, lane + 2) for word, _, _ in terms[idx]})
        for lane in (0, 1)
    ]


def exchange(terms):
    """Minimize full-warp exchanges between adjacent header consumers.

    With two 8-byte intervals the only aligned permutations start at
    words zero and two. A lane can send and receive one word per round.
    A redundant send fills the unused direction of a full exchange.
    """
    required = demands(terms)
    trials = []
    for bases in permutations((0, 2)):
        local = [list(range(b, b + 2)) for b in bases]
        missing = [
            sorted(set(request) - set(have))
            for request, have in zip(required, local, strict=True)
        ]
        bound = max(map(len, missing))
        lanes = [list(x) for x in local]
        rounds = []
        for i in range(bound):
            send = [
                missing[1 - j][i] if i < len(missing[1 - j]) else local[j][0]
                for j in (0, 1)
            ]
            need(all(v in local[j] for j, v in enumerate(send)), "invalid exchange")
            rounds.append([local[j].index(v) for j, v in enumerate(send)])
            for j in (0, 1):
                lanes[j].append(send[1 - j])
        need(
            all(set(x) <= set(y) for x, y in zip(required, lanes, strict=True)),
            "lost word",
        )
        trials.append(
            {"bases": list(bases), "moves": rounds, "slots": lanes, "rounds": bound}
        )
    return min(
        trials,
        key=lambda t: (t["rounds"], sum(a != b for a, b in t["moves"]), t["bases"]),
    )


def requests(widths):
    """Count 32-byte sector references, never L1/L2 hits or DRAM bytes.

    128 distinct rows spaced 1152 bytes per projection. Each header
    occupies a single aligned half-sector. A warp contains 16 adjacent
    lane pairs, each handling exactly one such header. A vector stays
    within a header. Count one warp instruction, then its distinct
    sectors. The same addresses recur in multiple instructions.
    """
    need(
        type(widths) is list
        and 1 <= len(widths) <= 5
        and all(type(x) is int for x in widths)
        and widths in ([4] * 5, [4] * 4, [8], [16]),
        "unknown read",
    )
    return {
        "sites": len(widths),
        "header_issued_lane_bytes": 256 * sum(widths),
        "header_unique_bytes": 128 * 16,
        "header_sector_references": 128 * len(widths),
        "header_unique_sectors": 128,
        "coeff_async_sector_references_mean": 576,
        "combined_sector_references_mean": 576 + 128 * len(widths),
    }


def plan(raw):
    need(
        sha(raw["pre292.md"]) == PLAN and sha(raw["mmq-load-tiles.cuh"]) == TILES,
        "different experiment",
    )
    for k, digest in [
        ("entry-packed.z", history.prior.PINS["entry-packed.z"]),
        ("sass-packed.z", history.prior.PINS["sass-packed.z"]),
        ("images280.json", history.d.V280),
        ("attest281.json", history.INPUTS["attest281.json"]),
        ("inventory230.json", history.INPUTS["inventory230.json"]),
    ]:
        need(sha(raw[k]) == digest, "foreign physical observation")
    parent = json.loads(raw["lesson291.json"])
    need(
        sha(encode(parent)) == PRIOR
        and parent["trial"] == history.PINS["attest290.json"]
        and parent["training_labels"] == 0
        and parent["next"] == "pause",
        "different predecessor",
    )
    image = json.loads(raw["images280.json"])["images"][CONTROL]
    loop = machine.summary(audit.expand(raw["sass-packed.z"]), image, CONTROL)
    ops = loop["mnemonics"]
    need(
        ops["LDG.E"] == 5
        and ops["STS.128"] == 1
        and sum(v for k, v in ops.items() if k.startswith("LDG.")) == 5
        and loop["loop_sites"]
        == json.loads(raw["attest281.json"])["static"][CONTROL]["loop_sites"],
        "no scalar target",
    )
    basis = decoder.derive()
    terms = lower(basis["ops"])
    costs = {
        k: requests(ws)
        for k, ws in ((CONTROL, [4] * 5), (SCALAR, [4] * 4), (WIDE, [16]), (PEER, [8]))
    }
    # The unmodified upstream review owns the timing interpretation.
    from . import dream_bank274 as search

    potential = search.plan(raw["inventory230.json"], raw["attest271.json"])[
        "ceiling_in_marker"
    ]
    need(0 < potential["delete_ns"] < potential["span_ns"], "timing source")
    return {
        "root": PRIOR,
        "plan": PLAN,
        "physical_loop": loop["text"],
        "evidence": "static_SM86_only",
        "basis": basis,
        "terms": terms,
        "demand": demands(terms),
        "exchange": exchange(terms),
        "control": CONTROL,
        "primary": WIDE,
        "comparisons": costs,
        "shared_store_change": False,
        "all_q4_ceiling": potential,
        "predicted_active_j8_ns": None,
        "measured_speedup": None,
        "grant": False,
        "launch": False,
        "adopt": False,
        "g2": False,
    }
