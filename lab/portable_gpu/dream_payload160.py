"""Partial source-level work audit for the fused Q4_K gate/up path only.

Never estimate elapsed time or bytes transferred on a device from these counts.
The X payload excludes scales, minima and all writes. The Y count includes
the padded last iteration. The same addresses may be referenced repeatedly.
"""

from collections import Counter

from . import dream_tilings158 as t
from .dream_match import need


def census():
    """Enumerate ggml_cuda_mmq_x_row and get_int_b4 for one load_tiles."""
    counts = Counter()
    for warp in range(8):
        for lane in range(32):
            for i0 in range(0, 128, 8):
                i = i0 + warp
                source = (i // 8) % 2
                row = (i // 16) * 8 + i % 8
                counts[source, row, lane] += 1
    need(
        len(counts) == 4096
        and set(counts.values()) == {1}
        and all(0 <= row < 64 for _, row, _ in counts),
        "wrong fused row coverage",
    )
    return len(counts)


def compact(counts):
    """Sufficient counts for J16 and J8. No expert identifiers or prompt data."""
    need(
        len(counts) == 256 and all(type(v) is int and 0 <= v <= 298 for v in counts),
        "malformed fanout",
    )
    tokens, rest = divmod(sum(counts), 8)
    need(not rest and 1 <= tokens <= 298 and max(counts) <= tokens, "impossible fanout")
    active = sum(t.divide(c, 16) for c in counts)
    small = sum(1 <= c % 16 <= 8 for c in counts)
    return active, small


def payload(width, tiles, per_call):
    ops = t.loads(width, tiles)
    return ops["x_stages"] * per_call + ops["y_words"]


def review(bounds, raw):
    need(t.sha(raw) == bounds["witness"], "unbound witnesses")
    per_call = census()
    values = t.PACK.iter_unpack(raw)
    for row in bounds["rows"]:
        for key in ("lower", "upper", "chosen_by_fixture"):
            active, small = compact(next(values))
            need(
                row["active"] == active and row[key] == 2 * active - small,
                "counter disagrees with labels",
            )
    need(next(values, None) is None, "trailing data")
    out = {}
    for half, group in bounds["summary"].items():
        rows = [r for r in bounds["rows"] if r["half"] == half]
        need(
            len(rows) == group["layers"] == 117 and group == t.fold(rows),
            "stale aggregate",
        )
        counts = [r["active"] for r in rows]
        stages = sum(counts)
        lower = sum(r["lower"] for r in rows)
        upper = sum(r["upper"] for r in rows)
        out[half] = {
            "j16": payload(16, stages, per_call),
            "j8_min": payload(8, lower, per_call),
            "j8_max": payload(8, upper, per_call),
            "j8_fixture": payload(
                8, sum(r["chosen_by_fixture"] for r in rows), per_call
            ),
            "forced_more": sum(
                payload(8, r["lower"], per_call) > payload(16, r["active"], per_call)
                for r in rows
            ),
            "forced_fewer": sum(
                payload(8, r["upper"], per_call) < payload(16, r["active"], per_call)
                for r in rows
            ),
        }
    # The CPU extract repeats each histogram across two operations.
    # Treat a histogram once, without claiming either operation was CUDA.
    seen = set()
    excerpts = []
    for row in bounds["histograms"]:
        if row["hist"] in seen:
            continue
        seen.add(row["hist"])
        a = row["j16_active"]
        b = row["j8_active"]
        excerpts.append(
            {
                "width": row["width"],
                "hist": row["hist"],
                "small": 2 * a - b,
                "j16": payload(16, a, per_call),
                "j8": payload(8, b, per_call),
            }
        )
    return {
        "unit": "source_words_qs_plus_padded_y",
        "x_words_per_call": per_call,
        "halves": out,
        "cpu_projections": excerpts,
        "timing": None,
        "transfer": False,
        "dynamic_traffic": None,
        "recommendation": None,
    }
