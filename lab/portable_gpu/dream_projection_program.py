"""Generate and validate the cross-column VNNI experiment.

Only the integer dependency graph is synthesized. The packing, decoding
and FP32 accumulation order are fixed. Issue depths are structural search
costs, never measured cycles or a prediction of GPU speed.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ironmule import expert_dot_program as grammar


@dataclass(frozen=True)
class Plan:
    depth: int
    adds: int
    live: int
    operations: tuple  # (word number, input index) or (-1, left, right)


def _plan(path):
    cost = grammar.Reduction(path).cost
    depth, ops = [], []
    for kind, a, b in path:
        if kind == grammar.ADD:
            ops.append((-1, a, b))
            depth.append(max(depth[a], depth[b]) + 1)
        else:
            ops.append((a, b))
            depth.append(3 + (0 if b == grammar.ZERO else depth[b]))
    return Plan(depth[-1], cost.sites - grammar.WORDS, cost.live, tuple(ops))


@lru_cache(maxsize=1)
def _choices():
    """Rescore Dream's full ordered-tree grammar, including non-default graphs."""
    choices = {}
    for tree in grammar._trees(0, grammar.WORDS):
        p = _plan(tree)
        cost = (p.depth + p.adds, p.adds, p.live)
        for limit in range(p.live, 5):
            if limit not in choices or cost < choices[limit][0]:
                choices[limit] = cost, p
    return tuple(choices[i][1] for i in range(1, 5))


def validate(plan):
    """Symbolic expansion rejects dropped or repeated words and dead code."""
    values, used, path = [], [], []
    for op, *args in plan.operations:
        if not all(type(x) is int for x in (op, *args)):
            raise ValueError("untyped operation")
        if op == -1 and len(args) == 2 and all(0 <= i < len(values) for i in args):
            value = values[args[0]] + values[args[1]]
            path.append((grammar.ADD, *args))
        elif 0 <= op < 8 and len(args) == 1 and -1 <= args[0] < len(values):
            value = (() if args[0] == -1 else values[args[0]]) + (op,)
            path.append((grammar.DOT, op, args[0]))
        else:
            raise ValueError("unknown or forward operation")
        used.extend(i for i in args if i >= 0)
        values.append(value)
    if (
        not values
        or values[-1] != tuple(range(8))
        or any(type(x) is not int for x in (plan.adds, plan.depth, plan.live))
        or plan != _plan(tuple(path))
        or sorted(used) != list(range(len(values) - 1))
    ):
        raise ValueError("non-partitioning reduction")


def program(limit=3):
    """Trade independent chains for extra additions, with bounded live state."""
    if type(limit) is not int or limit not in range(1, 5):
        raise ValueError("unsupported chain budget")
    plan = _choices()[limit - 1]
    validate(plan)
    return plan


def _lane(width, plan):
    suffix = {4: "", 8: "256", 16: "512"}[width]
    prefix = "_mm" + suffix
    bits = 32 * width
    i32 = f"__m{bits}i"
    zero = f"{prefix}_setzero_si{bits}()"
    convert = prefix + (
        "_maskz_cvtepi32_ps(0xffff, " if width == 16 else "_cvtepi32_ps("
    )
    rows = []
    for j, (op, *args) in enumerate(plan.operations):
        if op == -1:
            expr = f"{prefix}_add_epi32(a{args[0]}, a{args[1]})"
        else:
            prev = f"a{args[0]}" if args[0] >= 0 else zero
            digit = f"(load<Word>(q + {4 * op}) >> shift) & 0x0f0f0f0fu"
            word = f"{prefix}_set1_epi32(int({digit}))"
            expr = (
                f"{prefix}_dpbusd_epi32({prev}, {word}, load<{i32}>(x.bytes[g][{op}]))"
            )
        rows.append(f"            const auto a{j} = {expr};")
    schedule = "\n".join(rows)
    return f"""template<> struct Lane<{width}> {{
    static void project(const Byte *weight, const Columns<{width}>& x, float *out) {{
        auto acc = {prefix}_setzero_ps();
        for (int g = 0; g < 64; ++g) {{
            const auto w = weight + 144 * (g >> 3);
            const auto q = w + 16 + 32*((g >> 1) & 3);
            const int shift = 4*(g & 1);
{schedule}
            const auto dots = {convert}a{len(rows) - 1});
            const int t = g % 4;
            const Byte lo = w[4+t], mid = w[8+t], hi = w[12+t];
            const int scale = (g & 4) ? ((lo & 192) >> 2) | (hi & 15) : lo & 63;
            const int offset = (g & 4) ? ((mid & 192) >> 2) | (hi >> 4) : mid & 63;
            const auto d = {prefix}_set1_ps(rounded(fp16(w)*scale));
            const auto m = {prefix}_set1_ps(rounded(-fp16(w+2)*offset));
            const auto s = {prefix}_mul_ps(d, {prefix}_load_ps(x.scales[g]));
            const auto b = {prefix}_mul_ps(m, {prefix}_load_ps(x.sums[g]));
            acc = {prefix}_fmadd_ps(dots, s, acc);
            acc = {prefix}_add_ps(acc, b);
        }}
        {prefix}_store_ps(out, acc);
    }}
}};"""


def source(limit=3):
    plan = program(limit)
    template = Path(__file__).with_name("dream_projection_host.cpp").read_text("ascii")
    marker = "/* SYNTHESIZED_LANES */"
    if template.count(marker) != 1:
        raise ValueError("wrong synthesis boundary")
    body = "\n".join(_lane(w, plan) for w in (4, 8, 16))
    return template.replace(marker, body).encode("ascii")
