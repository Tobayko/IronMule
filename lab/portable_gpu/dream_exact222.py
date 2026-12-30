"""Finite synthesis of a CPU arithmetic repair. No timing or service action."""

from fractions import Fraction as F
from itertools import product
from pathlib import Path
from struct import pack

from ironmule._experience_store import encode, sha

from . import dream_round221_memory as prior
from .dream_match import need

rnd = prior.check.f32
RULES = ("width", "reverse", "fused", "convert", "separate")


def specs(witness):
    """Use one measured cancellation and independent arithmetic requirements."""
    need(prior.digest(witness) == prior.PINS["numeric221.json"], "foreign witness")
    row = witness["rows"][0]
    a, b, aa = row["words"]
    need(
        a == aa and a != b and row["case"] == 0 and not witness["bit_identical"],
        "missing disagreement",
    )
    half = F(1, 2**24)

    def step(v, scale=1, m=0):
        return ([v] + [0] * 7, [m] + [0] * 7, rnd(scale))

    return {
        "observed": ([([-127, 0, -3, 0, 127, 0, 0, 0], [0] * 8, rnd(F(-1, 10)))], a),
        "block_order": ([step(1), step(1, half), step(-1)], "00000000"),
        "fused": ([step(1, F(3, 10)), step(-3, F(1, 10))], "32000000"),
        "convert": (
            [step(-1, 30722896), ([3840480] * 7 + [3839535], [0] * 8, F(1))],
            "00000000",
        ),
        "minimum": ([step(1), step(0, 1, 1), step(1, half)], "00000000"),
    }


def simulate(rule, blocks):
    """Compositional semantics for the arithmetic grammar, in exact rationals."""
    width, reverse, fused, convert, separate = rule
    stride = width // 32
    a = b = F(0)

    def update(acc, term, scale):
        value = (rnd(term) if convert else term) * scale
        return rnd(acc + (value if fused else rnd(value)))

    for main, minimum, scale in reversed(blocks) if reverse else blocks:
        for j in range(0, 8, stride):
            a = update(a, sum(main[j : j + stride]), scale)
            m = sum(minimum[j : j + stride])
            if separate:
                b = update(b, m, scale)
            else:
                a = update(a, -m, scale)
    return pack(">f", float(rnd(a - b))).hex()


def infer(witness):
    tests = specs(witness)
    matches = []
    eliminated = []
    for rule in product((32, 64, 128, 256), *([(False, True)] * 4)):
        failures = [
            k for k, (rows, expect) in tests.items() if simulate(rule, rows) != expect
        ]
        if failures:
            eliminated.append([list(rule), failures])
        else:
            matches.append(rule)
    need(len(matches) == 1, "ambiguous or unsupported arithmetic")
    rule = matches[0]
    return {
        "rules": dict(zip(RULES, rule, strict=True)),
        "eliminated": eliminated,
        "observed": prior.PINS["numeric221.json"],
        "service": False,
    }


def reduce_products(leaves):
    """Pairwise signed 16-bit SIMD tree. Reject any potentially saturating edge."""
    need(leaves and all(0 < bound < 32768 for _, bound in leaves), "leaf overflow")
    while len(leaves) > 1:
        layer = []
        for i in range(0, len(leaves) - 1, 2):
            (lhs, x), (rhs, y) = leaves[i : i + 2]
            need(x + y < 32768, "partial overflow")
            layer.append((f"_mm256_add_epi16({lhs}, {rhs})", x + y))
        leaves = layer + ([leaves[-1]] if len(leaves) % 2 else [])
    return leaves[0]


def lower(report):
    """Emit the supported reduction, with a shared weight load per four rows."""
    r = report["rules"]
    need(
        r["width"] == 256
        and r["separate"]
        and not r["reverse"]
        and r["convert"]
        and r["fused"],
        "no exact lowering",
    )
    main_bound = r["width"] * 15 * 128 * 63
    min_bound = r["width"] * 128 * 63
    need(max(main_bound, min_bound) < 2**31, "superblock overflow")
    loads = []
    products = []
    for j in range(4):
        for side in range(2):
            loads.append(
                f"const auto w{j}{side} = unpack(q + {64 * j + 32 * side}, g);"
            )
        products.append(f"const auto y{j} = broadcast(t + {32 * j});")
    for side in range(2):
        terms = [
            (f"_mm256_maddubs_epi16(w{j}{side}, y{j})", 2 * 15 * 128) for j in range(4)
        ]
        expr, bound = reduce_products(terms)
        products.append(f"const auto part{side} = _mm256_madd_epi16({expr}, ones);")
    products.extend(
        (
            "const auto paired = _mm256_hadd_epi32(part0, part1);",
            "const auto dot = _mm256_permute4x64_epi64(paired, 0xd8);",
        )
    )
    finish = []
    for name, factor, term in (
        ("primary", "d", "_mm256_mullo_epi32(dot, scales)"),
        ("minimum", "dmin", "_mm256_mullo_epi32(sum, mins)"),
    ):
        products.append(f"{name}[i] = _mm256_add_epi32({name}[i], {term});")
        finish.append(
            f"acc_{name}[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps({name}[i]), "
            f"_mm256_mul_ps({factor}, yscale), acc_{name}[i]);"
        )
    finish.append("++updates;")
    return {
        "load": loads,
        "reduce": products,
        "commit": finish,
        "partial_bound": bound,
        "main_bound": main_bound,
        "minimum_bound": min_bound,
    }


def generate(witness):
    report = infer(witness)
    lowered = lower(report)
    old = prior.check.source()
    head = old[old.index(b"using W =") : old.index(b"static void inputs(")]
    driver = Path(__file__).with_suffix(".cpp").read_text()
    for key in ("load", "reduce", "commit"):
        mark = "// @" + key
        need(driver.count(mark) == 1, "missing lowering site")
        driver = driver.replace(mark, "\n".join(lowered[key]))
    driver = driver.replace("// @packing", head.decode())
    body = driver[
        driver.index("static int repair(") : driver.index("static void read_exact(")
    ]
    need(
        "ggml_" not in body and "baseline(" not in body and "@" not in driver,
        "invalid repair",
    )
    source = driver.encode()
    return source, {
        **report,
        "emission": sha(encode(lowered)),
        "unit": sha(source),
        "bounds": {k: v for k, v in lowered.items() if k.endswith("_bound")},
    }
