"""Independent, direct per-token oracle for the complete V481 maps.

Use every actual selected expert in each captured subgraph, no tile
sampling and no device. No weights or activations in public receipts.
"""

from pathlib import Path
from struct import pack

import numpy as np

from ironmule import expert_probe, expert_tiles
from ironmule._experience_store import encode, sha

from . import dream_bank278 as old
from . import dream_pairs480_host as host
from . import dream_pairs481_verify as review
from .dream_match import need

PLAN = "af5f1e4710d2f270f53a9c555aa0a21c6f46ee966864e5826fb2f5c41b7edf72"
CPU = "9dcbe14f6ae31dd68a19493b05c350c1b7433da262233fb3f91224bf241cf44c"
HEADER = "25baf92b35512dcbcf7895c29454ba4b71d8fec7e24ea05e7511727ea768d28f"
DIRECTORY = "2121ae6df42739fc41f3cb275ed430dec7dc879b9c2f30765ecf33c152fdf3b6"
FRESH = "d03fda9b5201b94a92a24b87b8df3451d67cc0423f7c2702eaa663f95dc46d48"
SIZES = tuple(n for seq in review.WIDTHS for n in seq)
SLAB = 589824
STRIDE = 8 * 1024 * 8


def program(parent, units, common):
    """The coefficient transformation is identical in each sealed branch."""
    cpp = Path(__file__).with_name("dream_pairs484.cpp").read_bytes()
    base, header = host.program(parent, units)
    need(
        sha(cpp) == CPU and sha(header) == HEADER and common == header,
        "changed simulation",
    )
    marker = b'#include "warp.h"'
    need(base.count(marker) == 1, "invalid address projection")
    start = b"const unsigned dm293=w0;"
    stop = b"const half2 dm="
    code = parent[parent.index(start) : parent.index(stop, parent.index(start))]
    need(
        parent.count(code) == 2
        and all(units[k].count(code) == 4 for k in ("ag", "wg", "tg")),
        "unmatched coefficients",
    )
    return {
        "main.cpp": cpp,
        "scale.h": code.strip() + b"\n",
        "map.h": base[: base.index(marker)] + marker + b"\n",
        "warp.h": header,
    }


def manifest(programs):
    return {k: sha(v) for k, v in programs.items()}


def account(histograms):
    """Compute full-grid invariants independently of emitted addressing."""
    need(len(histograms) == 3, "layer count")
    n = expert_tiles.size(histograms[0])
    need(
        2 <= n <= 256 and all(expert_tiles.size(h) == n for h in histograms),
        "input extent",
    )
    groups = active = 0
    totals = {k: 0 for k in ("packed", "header", "right", "ids")}
    for hist in histograms:
        model = expert_tiles.charge(hist, expert_probe.PAIR)
        groups += model["groups"]
        active += model["occupied"]
        for k in totals:
            totals[k] += model[k]
    elements = 3 * n * 8 * 1024
    slots = active * 8 * 1024
    return {
        "tokens": n,
        "layers": 3,
        "pairs": groups,
        "single": active - 2 * groups,
        "blocks": 8 * active,
        "elements": elements,
        "masked": slots - elements,
        "dots": slots * 64,
        "descriptors": 3 * (n + 256),
        **totals,
    }


def _organize(items):
    need(len(items) == 3 * len(SIZES), "missing input")
    for pos, (label, layer, ids, extra, x) in enumerate(items):
        n = SIZES[pos // 3]
        need(
            label == ["forward", pos // 3]
            and type(layer) is int
            and layer == pos % 3
            and extra is None,
            "wrong origin",
        )
        need(
            expert_tiles.size(expert_tiles.from_ranks(ids)) == n
            and x.dtype == np.dtype("<f4")
            and x.shape == (n, 2048)
            and np.isfinite(x).all(),
            "input layout",
        )


def panel(items):
    _organize(items)
    docs = []
    for i, n in enumerate(SIZES):
        source = items[3 * i : 3 * i + 3]
        counts = [expert_tiles.from_ranks(row[2]) for row in source]
        bindings = [
            {"ids": sha(row[2]), "values": sha(row[4].tobytes())} for row in source
        ]
        vec = pack("<II", 0x34384D49, n)
        for _, _, routes, _, tensors in source:
            q = old.oracle.quantize(tensors)[2]
            need(
                q.dtype == np.dtype("u1") and q.shape == (n, 16, 144),
                "activation packing",
            )
            vec += routes + q.tobytes()
        need(len(vec) == 8 + 3 * n * (8 + 16 * 144), "packed graph")
        proof = account(counts)
        docs.append(
            {
                "index": i,
                "n": n,
                "source": bindings,
                "program": sha(vec),
                "counts": proof,
                "expected": proof["elements"] * 8,
            }
        )
        yield vec, docs[-1]


def project(items, layer, read_weights, write_weights):
    """Accumulate each selected expert independently in token/rank order.

    This path never reads a CTA table, launch tiling, pair or scatter map.
    Multiple graphs may share weight decoding. Limit the numerical scratch
    for each expert even when every prompt chooses that same expert.
    """
    _organize(items)
    need(type(layer) is int and 0 <= layer < 3, "wrong layer")
    selected = items[layer::3]
    routes = np.frombuffer(b"".join(row[2] for row in selected), dtype="u1")
    values = np.concatenate([row[4] for row in selected])
    n = sum(SIZES)
    need(len(routes) == 8 * n and values.shape == (n, 2048), "partial graph")
    # Compute quantization independent of the worker's per-graph packing.
    compressed = old.oracle.quantize(values)
    result = np.empty((8 * n, 1024, 2), dtype="<f4")
    visits = np.zeros(len(routes), dtype="u1")
    touched = 0
    extremes = 0
    for e in range(256):
        slots = np.flatnonzero(routes == e)
        if not len(slots):
            write_weights(layer, e, None)
            continue
        planes = read_weights(layer, e)
        need(
            len(planes) == 2 and all(len(buf) == SLAB for buf in planes),
            "bad Q4 planes",
        )
        write_weights(layer, e, planes)
        touched += 1
        decoded = [old.oracle.decode(buf, 4) for buf in planes]
        for offset in range(0, len(slots), 96):
            ids = slots[offset : offset + 96]
            need(not visits[ids].any(), "duplicate column")
            q = tuple(x[ids // 8] for x in compressed)
            outputs = np.concatenate(
                [old.oracle.project(v, q) for v in decoded], axis=1
            )
            need(
                outputs.shape == (len(ids), 1024, 2)
                and outputs.dtype == np.dtype("<f4")
                and np.isfinite(outputs).all(),
                "numerical response",
            )
            result[ids] = outputs
            visits[ids] = 1
            extremes += old.oracle.changes(outputs[..., 0], outputs[..., 1])
    need((visits == 1).all() and np.isfinite(result).all(), "missing result")
    return result, {
        "experts": touched,
        "routed": int(visits.sum()),
        "values": int(result.size),
        "split_fused_different": extremes,
        "digest": sha(result.tobytes()),
    }


def verify(expected, raw, counts):
    need(
        type(raw) is bytes
        and len(raw) == expected["expected"]
        and sha(raw) == expected["answer"],
        "different preactivation",
    )
    need(encode(counts) == encode(expected["counts"]), "different address coverage")
    return {
        "graph": expected["index"],
        "physical_values": len(raw) // 4,
        "output": sha(raw),
        "coverage": sha(encode(counts)),
        "gpu": False,
        "service": False,
    }
