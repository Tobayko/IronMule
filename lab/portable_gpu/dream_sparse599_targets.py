"""Preregister one interpretable forecast for the narrow operator.

Only the original primary profile supplies weights. Charge source work at
one instruction per active warp for a fixed subset of primitives. The gap
is a break-even threshold, not a prediction of runtime or a SASS count.
Keep all issued, enabled and lane numbers separate during observation.
"""

from ironmule import expert_warp_packets as warp
from ironmule import expert_width_budget as work
from ironmule._experience_store import encode, sha

from . import dream_sparse599_proof as proof
from .dream_match import need


def estimate(program, width, price, schedule):
    need(
        type(program) is warp.Program
        and type(width) is int
        and width in (1, 2)
        and all(
            type(price[k]) is int and price[k] > 0
            for k in (
                "issued",
                "global_input",
                "global_output",
                "shared_read",
                "shared_write",
            )
        ),
        "unpriced route",
    )
    waves = program.workers.owners // 32 * width
    planes = program.planes
    arithmetic = work.Scope(width).arithmetic()
    need(
        waves * planes == 4 * width and arithmetic["dp4a"] == waves * planes * 64 * 64,
        "wrong number of integer groups",
    )
    proxies = {
        **arithmetic,
        "join": waves * planes * 64 * 8 * (program.reduction.cost.sites - 8),
        "send": 36 * 64,
        "payload_and_header": waves * planes * 9 * 64,
        "input": waves * 64,
        "exchange": waves * 72 * 64,
        "scale": waves * planes * 8 * 64,
        "finish": waves * 8 * int(planes == 1),
    }
    # Excludes control, masked work, all indexing and unpacking, casts
    # other than I2F, half operations, memory hazards, and the final GLU.
    subtotal = sum(proxies.values())
    margin = price["issued"] - subtotal - 1
    bill = schedule["work"]
    need(
        margin > 0
        and program.workers.account(width) == bill
        and price["global_output"] == bill["global_output"]
        and all(
            price[k] >= bill[k] for k in ("global_input", "shared_read", "shared_write")
        ),
        "insufficient structural work margin",
    )
    return {
        "proxy": proxies,
        "subtotal": subtotal,
        "unpriced_limit": margin,
        "reference_issued": price["issued"],
        "remaining_per_k_warp": divmod(margin, 512)[0],
        "byte_change": {
            k: bill[k] - price[k]
            for k in ("global_input", "global_output", "shared_read", "shared_write")
        },
    }


def predict(prior, prices):
    need(
        prior["selector"] == "original.primary"
        and prior["target"] == [1, 2]
        and prior["algorithm"] == "integer_dp4a_two_ordered_fp32_updates"
        and prior["device"] is False,
        "unverified width choice",
    )
    original = prior["panels"]["original"]["primary"]
    sizes = original["hist"][1:3]
    need(
        original["layers"] == 9 and all(type(n) is int and n > 0 for n in sizes),
        "missing two-column population",
    )
    laws = proof.prove()
    forecasts = {}
    for p in warp.programs():
        a = laws[p.key]
        b = {
            str(k): estimate(p, k, prices[str(k)], a["widths"][str(k)]) for k in (1, 2)
        }
        # Prefer fewer primed instructions, then address simplicity.
        # No future labels or outcomes in the ordering.
        weighted = sum(b[str(k)]["subtotal"] * f for k, f in enumerate(sizes, 1))
        forecasts[p.key] = {
            "arms": p.wire(),
            "shape": sha(encode(a)),
            "order": [weighted, p.layout.priority()[0], p.reduction.cost.depth, p.key],
            "costs": b,
        }
    rank = sorted(forecasts, key=lambda k: forecasts[k]["order"])
    return {
        "target": prior["selector"],
        "index": original["index"],
        "width_frequencies": sizes,
        "weights": sha(encode(prices)),
        "reference": sha(encode(laws)),
        "variants": forecasts,
        "preference": rank,
        "tests": [
            {"factor": "one_to_two_banks", "metric": "issued", "direction": "lower"},
            {
                "factor": "one_to_two_accumulators",
                "metric": "issued",
                "direction": "higher",
            },
            {"factor": "scatter_metadata", "metric": "issued", "direction": "higher"},
        ],
        "break_even": "charged_subset_only",
        "trained": False,
        "service": False,
        "device": False,
        "ttft": None,
        "throughput": None,
        "grant": False,
    }
