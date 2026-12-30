"""Lower bounded producer permutations to one extra offline SM86 entry."""

from ironmule._experience_store import encode

from . import dream_matrix411 as gen
from . import dream_matrix417 as planner
from .dream_match import need

MARKER = "IRONMULE_MATRIX418_OFFLINE"
once = gen.base.cuda.once
ROW = "const int r=tid/2, half_index=tid%2;"
MAPPED = "const int r=im418_writer(tid), half_index=tid%2;"


def name(arm):
    need(type(arm) is str and arm in planner.ARMS, "unknown intervention")
    return "im_matrix418_" + arm


def symbol(arm):
    fun = name(arm)
    return gen.base.cuda.compact.fixed.SYMBOL.replace(
        "12im_fixed_mmq", str(len(fun)) + fun
    )


def _writer(terms):
    pieces = []
    for term in terms:
        part = f"(tid & {term['mask']})"
        shift = term["shift"]
        if shift:
            part = f"({part} {'<<' if shift > 0 else '>>'} {abs(shift)})"
        pieces.append(part)
    return "IM275_FN int im418_writer(int tid) { return " + " | ".join(pieces) + "; }\n"


def _edits(cfg):
    if cfg["mapping"]:
        yield "#undef IM275_FN", _writer(cfg["mapping"]) + "#undef IM275_FN"
        yield ROW, MAPPED
    if cfg["bounds"] is not None:
        pivot = "static __global__ void " + gen.name(cfg["parent"]) + "("
        yield (
            pivot,
            pivot.replace("void ", f"void __launch_bounds__(256, {cfg['bounds']}) "),
        )


def generate(stock, raw, design, arm):
    need(encode(design) == encode(planner.plan(raw)), "frontier drift")
    new = name(arm)
    case = design["cases"][arm]
    parent = case["parent"]
    old = gen.name(parent)
    source = gen.generate(stock, raw, gen.planner.plan(raw), parent).decode("ascii")
    need(
        source.count(old) == source.count(gen.MARKER) == 2
        and source.count(ROW) == 1
        and MARKER not in source
        and new not in source
        and "im418_writer" not in source,
        "unrecognized parent",
    )
    result = source
    operations = list(_edits(case))
    for before, after in operations:
        result = once(result, before, after)
    result = result.replace(old, new).replace(gen.MARKER, MARKER)
    restored = result.replace(new, old).replace(MARKER, gen.MARKER)
    for before, after in reversed(operations):
        restored = once(restored, after, before)
    need(restored == source and operations, "unknown side effects")
    return result.encode("ascii")
