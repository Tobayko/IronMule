"""Reconcile a complete MoE layer at one fixed, tagged J8 launch contract.

Charges are CPU-observed dynamic paths indexed by logical output width.
The unit is work, never time. Include empty slots and the full producer.
Keep enabled warps and active lanes distinct from issued warp instructions.
"""

from ._experience_store import encode, sha
from .expert_seam_cost import Layout
from .trial_history import require

BASE = (
    "issued",
    "enabled",
    "lanes",
    "global_input",
    "global_output",
    "shared_read",
    "shared_write",
)
EXTRA = ("front", "loop", "tail", "outputs", "mma", "fp32_fma")
NAMES = ("empty", "1-2", "3-4", "5-8", "9-16")
RANGES = ((0, 1), (1, 3), (3, 5), (5, 9), (9, 17))


def _work(item, keys):
    require(type(item) is dict and set(item) == set(keys))
    require(all(type(v) is int and 0 <= v < 1 << 40 for v in item.values()))
    require(
        0 < item["enabled"] <= item["issued"]
        and item["enabled"] <= item["lanes"] <= 32 * item["enabled"]
    )
    require(all(item[k] % 4 == 0 for k in BASE[3:]))


def table(entries):
    """Check one fixed two-plane, 512-output Q4_K reader over all 17 widths."""
    require(type(entries) is tuple and len(entries) == 17)
    for n, item in enumerate(entries):
        _work(item, BASE + EXTRA)
        active = int(n > 0) + int(n > 8)
        require(item["issued"] == sum(item[k] for k in ("front", "loop", "tail")))
        require(item["mma"] == 131072 * active and item["outputs"] == 512 * n)
        require(item["global_output"] == 2048 * n)
        require(
            (item["loop"] > 0)
            == (item["tail"] > 0)
            == (item["fp32_fma"] > 0)
            == bool(n)
        )
        require((item["shared_read"] > 0) == (item["shared_write"] > 0) == bool(n))
        require(item["global_input"] > 0)
    return sha(encode(entries))


def account(counts, producer, entries, expected):
    require(table(entries) == expected)
    layer = Layout.count(counts)
    n = layer.columns
    _work(producer, BASE)
    require(
        producer["global_input"] == 8192 * n
        and producer["global_output"] == 4096 + 80 * n
        and producer["shared_read"] == producer["shared_write"] == 32 * n
    )
    bands = {}
    for label, (start, stop) in zip(NAMES, RANGES, strict=True):
        widths = range(start, stop)
        fees = {
            k: sum(layer.widths[i] * entries[i][k] for i in widths)
            for k in BASE + EXTRA
        }
        groups = sum(layer.widths[i] for i in widths)
        bands[label] = {
            "work": fees,
            "groups": groups,
            "assignments": sum(i * layer.widths[i] for i in widths),
            "blocks": groups * 8 * (1 + int(start == 9)),
        }
    total = {k: sum(d["work"][k] for d in bands.values()) for k in BASE + EXTRA}
    require(total["outputs"] == 4096 * n and total["global_output"] == 16384 * n)
    require(
        sum(v["blocks"] for v in bands.values()) == 8 * (n + 256)
        and sum(v["assignments"] for v in bands.values()) == 8 * n
    )
    combined = {k: total[k] + producer[k] for k in BASE}
    require(
        total["front"] + total["loop"] + total["tail"] + producer["issued"]
        == combined["issued"]
    )
    return {
        "schema": "ironmule.tagged-shape-work/1",
        "table": expected,
        "layers": 1,
        "columns": n,
        "identity": sha(encode(counts)),
        "widths": list(layer.widths),
        "bands": bands,
        "producer": dict(producer),
        "reader": total,
        "combined": combined,
        "hardware_time": None,
        "hardware_observed": False,
        "service": False,
        "grant": False,
        "adopt": False,
    }
