"""Reconcile observed CPU selections, clocks and uninstrumented outputs."""

import json
from itertools import product
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_router_memory as archived
from . import dream_shape121 as earlier
from .dream_match import need

audit = archived.audit
check = earlier.history.check
ARCHIVE = "a70e11aac33810c3c1c24c5ab49c04556d5c64dbe425ee9c828ec7186e1a87f8"
SHAPES = {"equal": (110, 8), "mixed": (52, 8), "copy": (298, 16)}
PAIRS = tuple(product(range(2), repeat=2))


def originals(path):
    need(sha(path.read_bytes()) == ARCHIVE, "wrong router archive")
    with ZipFile(path) as z:
        return {name: z.read("changes/evidence/" + name) for name in archived.PINS}


def ranks(streams, half, layer):
    """The log is in logical-stream order. GGML used physical slot order."""
    first = sorted((s["calls"][0] for s in streams), key=lambda c: c["slot"])
    need(
        type(layer) is int
        and 0 <= layer < 3
        and [c["slot"] for c in first] == [0, 1]
        and all(
            c["span"] == [0, half] and c["selected"] == [half - 1, 2 * half - 1]
            for c in first
        ),
        "not a complete joint projection",
    )
    return b"".join(
        audit.prev.prev.layer_ids(c["trace"]["layers"][layer], half).tobytes()
        for c in first
    )


def endpoints(a, b):
    lhs = [stamp for s in a for stamp in audit.prev.ends(s)]
    rhs = [stamp for s in b for stamp in audit.prev.ends(s)]
    need(len(lhs) == len(rhs) == 6, "partial endpoint")
    return {
        "distributions": sum(u[0] != v[0] for u, v in zip(lhs, rhs, strict=True)),
        "argmax": sum(u[1] != v[1] for u, v in zip(lhs, rhs, strict=True)),
        "reference": sha(encode(rhs)),
        "observed": sha(encode(lhs)),
    }


def extract(files):
    need({k: sha(v) for k, v in files.items()} == archived.PINS, "unbound CPU excerpt")
    reader = json.loads(files["reader.json"])
    stock = json.loads(files["stock.json"])
    inputs = {tuple(r["case"]): r["prompt"] for r in json.loads(files["inputs.json"])}
    pairs = audit.reconcile(reader, stock)
    need(
        len(reader) == 192 and len(stock) == 84 and len(set(inputs.values())) == 12,
        "incomplete observations",
    )
    records = []
    payload = bytearray()
    for mode, (n, j) in SHAPES.items():
        for i, k in PAIRS:
            for rep in (0, 1):

                def arm(name, mode=mode, i=i, k=k, rep=rep):
                    return pairs[mode, i, k, name, rep]

                current = arm("stock")
                group = [ranks(current, n // 2, b) for b in range(3)]
                comparisons = {}
                for name in audit.panel.ARMS:
                    candidate = arm(name)
                    comparisons[name] = {
                        "changed_ranks": [
                            sum(
                                a != b
                                for a, b in zip(
                                    u, ranks(candidate, n // 2, l), strict=True
                                )
                            )
                            for l, u in enumerate(group)
                        ],
                        "changed_final_ids": sum(
                            v["calls"][0]["trace"]["router"]["ids"]
                            != w["calls"][0]["trace"]["router"]["ids"]
                            for v, w in zip(candidate, current, strict=True)
                        ),
                        "stock": endpoints(candidate, current),
                        "full": endpoints(candidate, arm("serial")),
                    }
                records.append(
                    {
                        "key": [mode, i, k, rep],
                        "n": n,
                        "tile": j,
                        "input": [inputs[mode, 0, i], inputs[mode, 1, k]],
                        "offset": len(payload),
                        "digests": [sha(p) for p in group],
                        "arms": comparisons,
                    }
                )
                payload.extend(b"".join(group))
    data = bytes(payload)
    return data, {
        "observations": records,
        "digest": sha(data),
        "cpu_excerpt": True,
        "timing_eligible": False,
        "router": archived.PINS,
        "archive": ARCHIVE,
    }


def unpack(data, proof):
    need(
        type(data) is bytes
        and sha(data) == proof["digest"]
        and proof["router"] == archived.PINS
        and proof["archive"] == ARCHIVE
        and proof["cpu_excerpt"]
        and not proof["timing_eligible"],
        "foreign ranks",
    )
    selections = {}
    order = ([mode, i, k, rep] for mode in SHAPES for i, k in PAIRS for rep in (0, 1))
    start = 0
    for row, key in zip(proof["observations"], order, strict=True):
        n, j = SHAPES[key[0]]
        need(
            encode(row["key"]) == encode(key)
            and (row["n"], row["tile"]) == (n, j)
            and row["offset"] == start,
            "reordered ranks",
        )
        cells = [data[start + b * 8 * n : start + (b + 1) * 8 * n] for b in range(3)]
        need(
            [sha(p) for p in cells] == row["digests"]
            and all(
                len(p) == n * 8
                and all(len(set(p[x : x + 8])) == 8 for x in range(0, n * 8, 8))
                for p in cells
            ),
            "bad projection",
        )
        selections[tuple(key)] = cells
        start += 24 * n
    need(start == len(data), "trailing observations")
    return selections


def clock(raw):
    """Every matrix window and histogram comes from the same V110 operation."""
    files = {k: raw["cpu-" + k] for k in earlier.CPU}
    need({k: sha(v) for k, v in files.items()} == earlier.CPU, "unbound CPU clocks")
    logs = {k: json.loads(v) for k, v in files.items()}
    trace = logs["routed.json"]
    check.panel(
        trace,
        "trace",
        logs["stock.json"]["identity"],
        logs["split.json"]["binary"],
        check.CASES,
        (1,),
        logs["reference.json"],
    )
    recordings = []
    for row in trace["records"]:
        analysis = check.trace(row)
        n = 2 * row["case"][2]
        operations = []
        for i, op in enumerate(row["ops"][:6]):
            counts = list(check.widths(op["widths"], n).elements())
            _, _, parts = check.split(op["workers"])
            active = sum(parts[k] for k in ("dual", "single", "dot_barrier"))
            operations.append(
                {
                    "ordinal": i,
                    "tiles": sum((c + 7) // 8 for c in counts),
                    "busy": sum(c > 0 for c in counts),
                    "peak": max(counts),
                    "pairs": sum(c * (c - 1) // 2 for c in counts),
                    "hist": sha(encode(sorted(counts))),
                    "matrix_ns": active,
                    "route_alone_ns": parts["route"],
                }
            )
        need(
            sum(v["matrix_ns"] for v in operations) == analysis["matrix_ns"]
            and sum(v["route_alone_ns"] for v in operations)
            == analysis["full_ns"].get("route", 0),
            "different CPU partition",
        )
        recordings.append(
            {
                "n": n,
                "case": row["case"],
                "ops": operations,
                "parts": analysis,
                "distinct_histograms": len({v["hist"] for v in operations}),
            }
        )
    return recordings
