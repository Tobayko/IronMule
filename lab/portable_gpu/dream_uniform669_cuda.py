"""Specialize the proved uniform operation at selected Q4 reader call sites."""

import re
import sys
from dataclasses import dataclass

from ironmule import expert_constant_route as rule
from ironmule._experience_store import encode, sha

from . import dream_stripes657_cuda as basis
from .dream_match import need

BASE = basis.BASE
PLAN = "1a03e75e292d724f38e5f2213b6b3203184364908ae635648385c1302318c859"
INCLUDE = "9ba0f37a0484427e7c211d07f37adaa031598814b973a36a313d201fe260f3f4"
UNARY = "a8c7e041000ba4e90b37842a3d21003a6d4f83808a118bcb96f86c183ba84e52"
ROOT = "im_columns631_7"
OP = "GGML_GLU_OP_SWIGLU"
GUARD = "args.fusion.glu_op == " + OP
INVOKE = "<8><<<block_nums_xy_tiling, block_dims, 18720, stream>>>("
SPECIAL = "<GGML_TYPE_Q4_K, J, false, false, GGML_PREC_Q8, true>("
FUNC = ("im480_process", "im275_process", "im_fold631_7")
TYPES = tuple(
    "GGML_GLU_OP_" + s
    for s in (
        "REGLU",
        "GEGLU",
        "SWIGLU",
        "SWIGLU_OAI",
        "GEGLU_ERF",
        "GEGLU_QUICK",
        "SWIGLU_CLAMP",
    )
)
PROP = rule.Invariant(
    TYPES, GUARD, "args.fusion.glu_op", "op", tuple((m, "op") for m in rule.MODES)
)
FLAGS = {"service": False, "grant": False, "device": False, "eligible": False}


def bind_vendor(stock):
    head = stock["include/ggml.h"]
    abi = stock["src/ggml-cuda/unary.cuh"]
    need(sha(head) == INCLUDE and sha(abi) == UNARY, "unknown activation")
    enum = head.split(b"enum ggml_glu_op {", 1)[1].split(b"};", 1)[0].decode()
    names = tuple(v.strip() for v in enum.split(",") if v.strip())
    need(names == (*TYPES, "GGML_GLU_OP_COUNT") and names[2] == OP, "wrong enum")
    exact = "case " + OP + ":\n            return up * ggml_cuda_op_silu_single(gate);"
    need(abi.count(exact.encode()) == 1, "wrong epilogue")
    return sha(encode([names, exact]))


def _arguments(text):
    return tuple(s.strip() for s in text.split(","))


def calls(before):
    """Match only the sole guarded launch and its three internal calls."""
    need(type(before) is str and sha(before.encode()) == BASE, "unbound dispatch")
    head = "static __global__ void " + ROOT + "("
    invoke = ROOT + INVOKE
    need(
        before.count(ROOT) == 2 and before.count(head) == before.count(invoke) == 1,
        "foreign route",
    )
    params, body = before.split(head)[1].split(") {", 1)
    formal = _arguments(params)
    core = body.split("#else\n    NO_DEVICE_CODE;", 1)[0]
    need(
        len(formal) == 9
        and formal[7] == "ggml_glu_op op"
        and len(re.findall(r"\bop\b", core)) == 3,
        "wrong parameter",
    )
    caller = "static void launch_mul_mat_q(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {"
    route = body.split(caller, 1)[1]
    guard = route.split("            if (cc == 860 && ", 1)[1].split(
        ") {\n                " + invoke, 1
    )[0]
    terms = tuple(s.strip() for s in guard.split("&&"))
    actual = _arguments(
        route.split(invoke, 1)[1].split(");\n                return;", 1)[0]
    )
    need(
        "||" not in guard
        and ";" not in guard
        and terms.count(GUARD) == 1
        and guard.count(PROP.actual) == 1
        and len(actual) == len(formal)
        and actual[7:] == (PROP.actual, "args.fusion.glu_limit"),
        "unproved equality",
    )
    consumes = []
    sites = []
    for mode, name in zip(rule.MODES, FUNC, strict=True):
        prefix = name + SPECIAL
        need(core.count(prefix) == 1, "missing specialization")
        call = prefix + core.split(prefix, 1)[1].split(");", 1)[0] + ");"
        fields = _arguments(call[len(prefix) : -2])
        head = "static __device__ __forceinline__ void " + name + "("
        need(before.count(head) == 1, "unbound definition")
        params = _arguments(before.split(head, 1)[1].split(") {", 1)[0])
        argument = params.index("const ggml_glu_op glu_op")
        need(
            len(fields) == len(params) == (20 if mode == "pair" else 19)
            and argument == len(params) - 11
            and params[argument + 1] == "const float glu_limit"
            and fields[argument - 1 : argument + 2] == ("nullptr", "op", "limit")
            and call.count(", op, limit,") == 1,
            "foreign consumer",
        )
        consumes.append((mode, fields[argument]))
        sites.append(call)
    derived = rule.Invariant(
        TYPES,
        terms[terms.index(GUARD)],
        actual[7],
        formal[7].split()[1],
        tuple(consumes),
    )
    need(derived == PROP and derived.value == 2, "unknown op")
    return tuple(sites)


@dataclass(frozen=True, slots=True)
class Variant:
    index: int

    def __post_init__(self):
        need(type(self.index) is int and self.index in range(8), "wrong intervention")

    @property
    def key(self):
        return str(self.index)

    @property
    def assignments(self):
        return PROP.candidates()[self.index]

    def wire(self):
        count, stamp = PROP.prove(self.assignments)
        return {
            "uses": list(self.assignments),
            "control": stamp,
            "cases": count,
            "ordinal": PROP.value,
        }


def arms():
    return tuple(map(Variant, range(8)))


def select(prior):
    origin = basis.select(prior)
    return dict(
        order=list("73561240"),
        parent=origin["parent"],
        reference=BASE,
        conditions={a.key: a.wire() for a in arms()},
        selected=[],
        predicted="7",
        minimum=3584,
        footprint_percent=5,
        **FLAGS,
    )


def symbol(a):
    need(type(a) is Variant, "invalid variant")
    return "im_uniform669_" + a.key


def parent(a, base):
    need(type(a) is Variant, "invalid arm")
    return basis.parent(basis.Variant(0), base)


def changes(a, before):
    sites = calls(before)
    after = before.replace(ROOT, symbol(a))
    for expr, call in zip(a.assignments, sites, strict=True):
        need(after.count(call) == 1, "ambiguous consumer")
        after = after.replace(
            call, call.replace(", op, limit,", ", " + expr + ", limit,")
        )
    need(restore(a, after) == before, "not invertible")
    return after


def restore(a, after):
    name = symbol(a)
    need(
        type(after) is str and after.count(name) == 2 and ROOT not in after,
        "unexpected symbol",
    )
    result = after.replace(name, ROOT)
    for expr, fn in zip(a.assignments, FUNC, strict=True):
        call = fn + SPECIAL
        need(result.count(call) == 1, "unbound function")
        front, back = result.split(call)
        args, sep, tail = back.partition(");")
        key = ", " + expr + ", limit,"
        need(sep and args.count(key) == 1, "moved argument")
        result = front + call + args.replace(key, ", op, limit,") + sep + tail
    need(sha(result.encode()) == BASE, "different source")
    return result


def proof(a):
    return dict(
        header=BASE,
        program=a.wire(),
        matched=a.index.bit_count(),
        uniform=GUARD,
        enum=INCLUDE,
        implementation=UNARY,
        **FLAGS,
    )


def header(a, base):
    return changes(a, parent(a, base))


def probe(a, base):
    return basis.previous.wrapper(a, base, sys.modules[__name__], "669")


def prepare(base, stock, raw):
    bind_vendor(stock)
    return basis.build.prepare(base, stock, raw, sys.modules[__name__])
