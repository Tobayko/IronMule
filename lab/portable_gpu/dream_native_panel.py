"""Private Q4_K CPU panel. Original library is the numerical oracle."""

import ctypes as C
import sys
import time
from pathlib import Path
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_native_tiles as tiles

need = tiles.need
SIZES = (24, 52)
SEEDS = tuple(range(70100, 70108))
ORDERS = ("ABX", "BAX")
REPEAT = 5


def switch(lib):
    lib.im_tile.argtypes = [C.c_int]
    lib.im_tile.restype = None
    lib.im_hits.argtypes = []
    lib.im_hits.restype = C.c_uint64
    lib.im_tile(0)
    need(lib.im_hits() == 0, "initial counter")
    return lib


def fn(lib):
    gemm = getattr(lib, tiles.NAME)
    gemm.argtypes = [
        C.c_int,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_void_p,
        C.c_int,
        C.c_int,
    ]
    gemm.restype = None
    return gemm


def fixture(lib, seed, nr, nc=448):
    import numpy as np

    # Finite scales in the pinned K-block layout. Actual upstream quantizer for activations.
    rng = np.random.default_rng(seed)
    q4 = rng.integers(0, 256, (nc // 8 * 4, 1152), dtype=np.uint8)
    q4[:, :32] = (
        rng.uniform(0.00001, 0.001, (len(q4), 16)).astype(np.float16).view(np.uint8)
    )
    q8 = np.empty((nr // 4, 1168 * 4), dtype=np.uint8)
    x = rng.normal(size=(nr // 4, 4096)).astype(np.float32)
    quantize = lib.ggml_quantize_mat_q8_K_4x8
    quantize.argtypes = [C.c_void_p, C.c_void_p, C.c_int64]
    quantize.restype = None
    for i in range(len(x)):
        need(q8[i].ctypes.data % 16 == 0, "alignment")
        quantize(x[i].ctypes.data, q8[i].ctypes.data, 1024)
    return q4, q8


def trial(oracle, candidate, mode, seed, nr, nc=448):
    import numpy as np

    args = fixture(oracle, seed, nr, nc)
    before = sha(b"".join(v.tobytes() for v in args))
    result = np.full((nr + 2, 3584), -999.0, dtype=np.float32)
    params = (1024, result[1].ctypes.data, 3584, *[a.ctypes.data for a in args], nr, nc)
    fn(oracle)(*params)
    need(
        np.isfinite(result).all()
        and (result[1:-1, :nc] != -999.0).all()
        and (result[:, nc:] == -999.0).all()
        and (result[[0, -1]] == -999.0).all(),
        "oracle bounds",
    )
    expected = result.tobytes()
    f = fn(candidate)
    cases = nr in SIZES and nc == 448

    def invoke(width, repeats):
        result.fill(-999.0)
        candidate.im_tile(width)
        start = time.monotonic_ns()
        for _ in range(repeats):
            f(*params)
        elapsed = time.monotonic_ns() - start
        hits = candidate.im_hits()
        need(
            expected == result.tobytes()
            and hits == (repeats if width and cases else 0),
            "numeric or dispatch mismatch",
        )
        return [elapsed, hits]

    # Check every selected and fallback path outside the timing comparison.
    invoke(0, 1)
    invoke(mode, 1)
    times = []
    if cases:
        for order in ORDERS:
            times.append([invoke(mode if arm == "B" else 0, REPEAT) for arm in order])
    need(before == sha(b"".join(v.tobytes() for v in args)), "modified input")
    return {
        "seed": seed,
        "tile": mode,
        "rows": nr,
        "cols": nc,
        "input": before,
        "output": sha(expected),
        "times": times,
    }


def schedule():
    widths = tiles.WIDTHS
    for i, seed in enumerate(SEEDS):
        shapes = SIZES if i % 2 == 0 else SIZES[::-1]
        for rows in shapes:
            for tile in widths[i % 3 :] + widths[: i % 3]:
                yield tile, seed, rows, 448
    for tile in widths:
        for nr, nc in ((4, 448), (48, 448), (52, 432), (24, 464)):
            yield tile, 70109, nr, nc


def panel(stock, variant, pin):
    need(
        sha(stock.read_bytes()) == tiles.build.LIBS["ggml-cpu"]
        and sha(variant.read_bytes()) == pin,
        "libraries",
    )
    oracle = C.CDLL(str(stock))
    candidate = switch(C.CDLL(str(variant)))
    need(
        C.cast(fn(oracle), C.c_void_p).value != C.cast(fn(candidate), C.c_void_p).value,
        "same library",
    )
    data = [trial(oracle, candidate, *v) for v in schedule()]
    need(
        sha(stock.read_bytes()) == tiles.build.LIBS["ggml-cpu"]
        and sha(variant.read_bytes()) == pin,
        "drift",
    )
    return {
        "rows": data,
        "binary": pin,
        "reference": tiles.build.LIBS["ggml-cpu"],
        **tiles.trace.DENY,
    }


def review(record):
    known = {}
    estimates = {str(w): {str(n): [[], []] for n in SIZES} for w in tiles.WIDTHS}
    for item, key in zip(record["rows"], schedule(), strict=True):
        w, s, n, c = key
        need(
            encode([item[k] for k in ("tile", "seed", "rows", "cols")])
            == encode(list(key)),
            "panel identity",
        )
        pair = item["input"], item["output"]
        need(
            all(
                type(v) is str and len(v) == 64 and len(bytes.fromhex(v)) == 32
                for v in pair
            )
            and known.setdefault((s, n, c), pair) == pair,
            "different oracle output",
        )
        if n not in SIZES or c != 448:
            need(item["times"] == [], "fallback")
            continue
        for i, (order, samples) in enumerate(zip(ORDERS, item["times"], strict=True)):
            times = {}
            for arm, (elapsed, calls) in zip(order, samples, strict=True):
                need(
                    type(elapsed) is int
                    and elapsed > 0
                    and type(calls) is int
                    and calls == (REPEAT if arm == "B" else 0),
                    "counter",
                )
                times[arm] = elapsed
            estimates[str(w)][str(n)][i].append(
                times["B"] / min(times["A"], times["X"])
            )
    need(len({p[0] for p in known.values()}) == len(known), "duplicate inputs")
    stats = {
        w: {
            n: {
                "ratios": [median(group) for group in groups],
                "wins": [sum(t < 1 for t in group) for group in groups],
            }
            for n, groups in shapes.items()
        }
        for w, shapes in estimates.items()
    }
    eligible = []
    for w, shapes in stats.items():
        worst = max(x for v in shapes.values() for x in v["ratios"])
        if (
            worst < 1
            and min(x for v in shapes.values() for x in v["wins"]) > len(SEEDS) // 2
        ):
            eligible.append((worst, int(w)))
    return {
        "stats": stats,
        "tile": min(eligible)[1] if eligible else None,
        "distinct_inputs": len(known),
        "panel": sha(encode(record)),
        **tiles.trace.DENY,
    }


if __name__ == "__main__":
    print(encode(panel(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])).decode())
