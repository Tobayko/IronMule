"""Generate a bounded Q4_K header gather for the exact J8 test branch."""

from ironmule._experience_store import encode

from . import dream_bank275 as cuda
from . import dream_header292 as planner
from .dream_match import need

MARKER = "IRONMULE_V293_OFFLINE"


def name(arm):
    need(type(arm) is str and arm in planner.ARMS, "unknown lowering")
    return "im_header293_" + arm


def symbol(arm):
    word = name(arm)
    return cuda.compact.fixed.SYMBOL.replace("12im_fixed_mmq", str(len(word)) + word)


def expression(terms, slots):
    text = []
    for word, offset, mask in terms:
        need(word in slots and -32 < offset < 32 and 0 < mask < 1 << 32, "missing word")
        ref = f"w{slots.index(word)}"
        if offset:
            op = "<<" if offset > 0 else ">>"
            ref = f"({ref} {op} {abs(offset)})"
        text.append(f"({ref} & 0x{mask:08x}u)")
    return " | ".join(text)


def operands(arm, design):
    """Identical pure word computation for host audit and device execution."""
    name(arm)
    terms = design["terms"]
    peer = design["exchange"]
    slots = peer["slots"] if arm == planner.PEER else [list(range(4))] * 2
    body = []
    for field in ("dm", "sc", "mn"):
        alts = []
        for lane, sources in enumerate(slots):
            if field == "dm":
                code = f"w{sources.index(0)}"
            else:
                code = expression(terms[lane + (2 if field == "mn" else 0)], sources)
            alts.append(code)
        a, b = alts
        body.append(
            "            const unsigned "
            + field
            + "293="
            + (a if a == b else f"half_index ? ({b}) : ({a})")
            + ";"
        )
    return "\n".join(body)


def _vector(width, inputs):
    # Explicit width is part of the ablation. The test only handles known
    # nonaliasing Q4 operands and the existing 16-byte alignment guard.
    need(width in (1, 2, 4) and len(inputs) == width, "unsupported load")
    outputs = ", ".join(f'"=r"(w{i})' for i in inputs)
    suffix = f".v{width}" if width > 1 else ""
    regs = ", ".join(f"%{i}" for i in range(width))
    if width > 1:
        regs = "{" + regs + "}"
    return (
        f'            asm volatile("ld.global{suffix}.u32 {regs}, [%{width}];"'
        f' : {outputs} : "l"(from293) : "memory");'
    )


def gather(arm, design):
    name(arm)
    load = "            const auto *from293=reinterpret_cast<const char *>(p)"
    if arm == planner.SCALAR:
        # Keep each read explicit. This is the operator-count ablation.
        return "\n".join(
            "            {\n"
            + load
            + f"+{4 * i};\n"
            + _vector(1, [i])
            + "\n            }"
            for i in range(4)
        )
    if arm == planner.WIDE:
        return load + ";\n" + _vector(4, range(4))
    ex = design["exchange"]
    starts = ex["bases"]
    code = [
        load + f"+(half_index ? {4 * starts[1]} : {4 * starts[0]});",
        _vector(2, range(2)),
    ]
    need(ex["rounds"] == len(ex["moves"]) == 2, "unsupported exchange")
    for pos, (a, b) in enumerate(ex["moves"]):
        source = f"w{a}" if a == b else f"(half_index ? w{b} : w{a})"
        code.append(
            f"            w{pos + 2}=__shfl_xor_sync(0xffffffffu, {source}, 1, 32);"
        )
    return "\n".join(code)


def scales(arm, design):
    start = cuda._SCALES.index("            const int *scales=")
    end = cuda._SCALES.index("#pragma unroll", start)
    body = (
        "            unsigned w0, w1, w2, w3;\n"
        + gather(arm, design)
        + "\n"
        + operands(arm, design)
        + """
            const unsigned s=sc293, m=mn293;
            const half2 dm=__halves2half2(
                __ushort_as_half((unsigned short)dm293),
                __ushort_as_half((unsigned short)(dm293 >> 16))) * make_half2(1.0f,-1.0f);
"""
    )
    return cuda._SCALES[:start] + body + cuda._SCALES[end:]


def generate(stock, raw, design, arm):
    need(encode(design) == encode(planner.plan(raw)), "different header plan")
    inventory = raw["inventory230.json"]
    contrast = raw["attest271.json"]
    original = cuda.generate(
        stock,
        cuda.search.plan(inventory, contrast),
        planner.CONTROL,
        inventory,
        contrast,
    ).decode()
    before = cuda.name(planner.CONTROL)
    after = name(arm)
    changed = scales(arm, design)
    text = cuda.once(original, cuda._SCALES, changed)
    need(
        text.count(before) == text.count(cuda.MARKER) == 2
        and after not in text
        and MARKER not in text
        and text.count(cuda._BODY) == text.count(cuda._GROUP) == 1,
        "unscoped intervention",
    )
    result = text.replace(before, after).replace(cuda.MARKER, MARKER)
    need(
        cuda.once(
            result.replace(after, before).replace(MARKER, cuda.MARKER),
            changed,
            cuda._SCALES,
        )
        == original,
        "cannot restore",
    )
    return result.encode()
