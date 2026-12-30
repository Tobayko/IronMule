"""One expansion guided by an asymmetric screen. Freeze before fresh inputs."""

import ctypes as C
from statistics import fmean, median

from ironmule._experience_store import encode, sha

from . import dream_native_panel as panel
from . import dream_native_tiles as tiles

need = tiles.need
VALIDATE = tuple(range(70200, 70216))


def _supported(result, count):
    return min(result["wins"]) > count // 2 and max(result["ratios"]) < 1


def propose(screen):
    review = panel.review(screen)
    stats = review["stats"]
    candidates = [
        (max(s["24"]["ratios"]), int(w))
        for w, s in stats.items()
        if _supported(s["24"], len(panel.SEEDS))
        and not _supported(s["52"], len(panel.SEEDS))
    ]
    need(candidates and review["tile"] is None, "no asymmetric trigger")
    _, w = min(candidates)
    larger = w * 2
    need(larger == min(panel.SIZES) and w == max(tiles.WIDTHS), "unsupported extension")
    probabilities = {}
    for n, v in stats[str(w)].items():
        probabilities[n] = [(x + 1) / (len(panel.SEEDS) + 2) for x in v["wins"]]
    return {
        "screen": sha(encode(screen)),
        "repeat_width": w,
        "new_width": larger,
        "success_probability": probabilities,
        "expansion_prior": 0.5,
        "seeds": list(VALIDATE),
        "max_expansions": 1,
        "allow_fallback_only_for_unchanged_shape": True,
        **tiles.trace.DENY,
    }


def emit(raw, profile, screen):
    design = propose(screen)
    original = tiles.generate(raw, profile).decode()
    w = design["new_width"]
    key = "default: im_stock(n,s,bs,vx,vy,nr,nc); return;"
    new = f"case {w}: im_pack<{w // 4}>(n,s,bs,vx,vy,nr,nc); break;"
    return tiles.build.inject(original, key, new + "\n        " + key).encode()


def compile_followup(native, build, folder, profile, screen):
    raw = (native / "ggml/src/ggml-cpu" / tiles.UNIT).read_bytes()
    source = emit(raw, profile, screen)
    return tiles.build._compile(native, build, folder, tiles.UNIT, source)


def schedule(design):
    for i, seed in enumerate(VALIDATE):
        for nr in panel.SIZES[:: (-1 if i % 2 else 1)]:
            widths = design["repeat_width"], design["new_width"]
            for w in widths[:: (-1 if (i // 2) % 2 else 1)]:
                yield w, seed, nr, 448
    for w in (design["repeat_width"], design["new_width"]):
        for nr, nc in ((4, 448), (48, 448), (52, 432), (24, 464)):
            yield w, 70299, nr, nc


def collect(stock, candidate, digest, design):
    need(
        sha(stock.read_bytes()) == tiles.build.LIBS["ggml-cpu"]
        and sha(candidate.read_bytes()) == digest,
        "native identity",
    )
    oracle = C.CDLL(str(stock))
    lib = panel.switch(C.CDLL(str(candidate)))
    need(
        C.cast(panel.fn(oracle), C.c_void_p).value
        != C.cast(panel.fn(lib), C.c_void_p).value,
        "same library",
    )
    rows = [panel.trial(oracle, lib, *key) for key in schedule(design)]
    need(
        sha(stock.read_bytes()) == tiles.build.LIBS["ggml-cpu"]
        and sha(candidate.read_bytes()) == digest,
        "native drift",
    )
    return {
        "binary": digest,
        "prediction": sha(encode(design)),
        "rows": rows,
        **tiles.trace.DENY,
    }


def evaluate(screen, design, validation):
    need(
        encode(propose(screen)) == encode(design)
        and validation["prediction"] == sha(encode(design)),
        "prediction",
    )
    prior = {r["input"] for r in screen["rows"]}
    inputs = {}
    times = {}
    for row, key in zip(validation["rows"], schedule(design), strict=True):
        w, s, n, c = key
        need(
            encode(list(key))
            == encode([row[k] for k in ("tile", "seed", "rows", "cols")]),
            "phase",
        )
        pair = row["input"], row["output"]
        need(
            all(
                type(v) is str and len(v) == 64 and len(bytes.fromhex(v)) == 32
                for v in pair
            )
            and pair[0] not in prior
            and inputs.setdefault((s, n, c), pair) == pair,
            "input leakage or oracle disagreement",
        )
        if n not in panel.SIZES or c != 448:
            need(row["times"] == [], "control shape")
            continue
        for i, (order, samples) in enumerate(
            zip(panel.ORDERS, row["times"], strict=True)
        ):
            values = {}
            for arm, (elapsed, calls) in zip(order, samples, strict=True):
                need(
                    type(elapsed) is int
                    and elapsed > 0
                    and type(calls) is int
                    and calls == (panel.REPEAT if arm == "B" else 0),
                    "dispatch",
                )
                values[arm] = elapsed
            times.setdefault((w, n, i), []).append(
                values["B"] / min(values["A"], values["X"])
            )
    need(len({p[0] for p in inputs.values()}) == len(inputs), "duplicate validation")
    stats = {}
    scores = {}
    result = {}
    for n in panel.SIZES:
        choices = []
        for w in (design["repeat_width"], design["new_width"]):
            groups = [times[w, n, i] for i in (0, 1)]
            row = {
                "ratios": [median(group) for group in groups],
                "wins": [sum(v < 1 for v in group) for group in groups],
            }
            stats.setdefault(str(w), {})[str(n)] = row
            if _supported(row, len(VALIDATE)):
                choices.append((max(row["ratios"]), w))
            if w == design["repeat_width"]:
                scores[str(n)] = fmean(
                    (p - int(v < 1)) ** 2
                    for p, g in zip(
                        design["success_probability"][str(n)], groups, strict=True
                    )
                    for v in g
                )
        result[str(n)] = min(choices)[1] if choices else 0
    return {
        "decision": result,
        "validation": sha(encode(validation)),
        "stats": stats,
        "repeat_brier": scores,
        "untrained_brier": 0.25,
        "remaining_expansions": 0,
        "next": "cpu_pair" if any(result.values()) else "stop",
        **tiles.trace.DENY,
    }
