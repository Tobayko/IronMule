"""Independent C++20 lane, address, epoch and numerical witness for the staging schedules."""

import struct
from collections import Counter

from ironmule._experience_store import sha

from . import dream_matrix414_oracle as vectors
from . import dream_pipeline440 as gen
from . import dream_warp434 as earlier
from .dream_match import need

BODY = "448ce663699c3c5188ca94cd4b5010313cf96f809d62275d1beefee4ea13cf24"
ACTIONS = ("issue", "commit", "wait_all", "barrier", "consume")
once = gen.once


def reference(inp, out, meta):
    """Select whole independent oracle columns with no new floating arithmetic."""
    need(
        len(inp) == meta["input_bytes"]
        and meta["vectors"] == sha(inp)
        and len(out) == meta["output_bytes"]
        and meta["expect"] == sha(out)
        and inp[:8] == struct.pack("<4sI", b"IM78", 96),
        "unknown oracle stream",
    )
    i, j = 8, 0
    answers = []
    shapes = []
    for n in range(96):
        width = struct.unpack_from("<I", inp, i)[0]
        x, y = vectors.extent(width)
        data = [out[t : t + 8192] for t in range(j, j + y, 8192)]
        need(
            len(data) == width and all(len(z) == 8192 for z in data), "truncated answer"
        )
        shift = n % (width - 1) + 1 if width > 1 else 0
        order = [t % width for t in range(8)]
        order.extend((t + shift) % width for t in range(8))
        count = 1 + (7 - 3 * n) % 16
        columns = order[:count]
        need(
            all(c < width for c in columns)
            and (
                width == 1 or all(columns[c] != columns[c - 8] for c in range(8, count))
            ),
            "unhelpful second stripe",
        )
        answers.extend(data[t] for t in columns)
        shapes.append([width, columns])
        i += x
        j += y
    result = b"".join(answers)
    need(
        i == len(inp)
        and j == len(out)
        and Counter(len(c) for _, c in shapes) == dict.fromkeys(range(1, 17), 6)
        and len(result) == 816 * 8192
        and len(result) < 8 << 20,
        "incomplete challenge",
    )
    return result, {
        "width8": sha(out),
        "width16": sha(result),
        "sizes": [len(out), len(result)],
        "cases": shapes,
        "column_reuse": True,
        "fresh_data": False,
        "service_qualification": False,
    }


def _frame(template, body):
    need(sha(template) == earlier.host.HOST and sha(body) == BODY, "unbound template")
    src = template.decode("ascii")
    prefix = src[: src.index("template<int Count> struct Shared")]
    for fragment in (
        "static U __ushort_as_half(uint16_t x) { return x; }\n",
        "static U __halves2half2(U a, U b) { return a | (b << 16); }\n",
        "static uint4 make_uint4(U a, U b, U c, U d) { return {a, b, c, d}; }\n",
    ):
        prefix = once(prefix, fragment, "")
    prefix = once(
        prefix,
        "static U packed_y[16*8*36];",
        "static U original_y[16*8*36], packed_y[16*16*36];",
    )
    prefix = once(
        prefix, "static Result response[8][1024];", "static Result response[16][1024];"
    )
    product = src[
        src.index("static int product(") : src.index(
            "template<class T> [[gnu::noinline]] static void project"
        )
    ]
    return prefix + once(body.decode("ascii"), "// IM441_PRODUCT", product)


def _devices(text):
    p = text.index("IM275_FN int im275_q(")
    q = text.index("IM275_FN void im440_issue(", p)
    shared = text[p:q]
    need(shared.count("IM275_FN ") == 6, "unknown shared helpers")
    return shared.replace("IM275_FN ", "static ")


def _movement(text):
    code = text[
        text.index("IM275_FN void im440_issue(") : text.index("#undef IM275_FN")
    ]
    statements = code[
        code.index("            const int part =") : code.index(
            "            const unsigned addr ="
        )
    ]
    statements = once(statements, "const int * src = y + ", "const int src = ")
    statements = once(statements, "int * target = tile_y + ", "int target = ")
    head = """    struct Entry { int dest,src; bool valid; };
    static Entry send(int v,int panel,int kb0,int tile_y_j_sup) {
        constexpr int width440=width, ncols_y=width, sz=36;
"""
    return head + statements + "        return {target,src,valid!=0};\n    }\n"


def _operand(text):
    def line(start):
        return earlier._line(text, start)

    right = line("const unsigned v411=") + line("const unsigned i411=")
    comp = line("const int * slab = tile_y+")
    offset = comp.split("tile_y+", 1)[1].split(";")[0]
    need(text.count("((const half2 *)slab)[36*j+g%4]") == 1, "unbound scale layout")
    return (
        "    static int right(int pair,unsigned lane,int panel) {\n"
        "        (void)panel;\n" + right + "        return int(i411);\n    }\n"
        "    static int factor(int g,int j,int panel) {\n"
        "        (void)panel;\n        return " + offset + "+36*j+g%4;\n    }\n"
    )


def _stage(text, arm, parent):
    path = gen.path(arm)
    info = path.verify()
    L = path.local
    config = info["timeline"]
    base = earlier._line(text, "int * tile_y = im_stage + J + span440*")
    expr = base.split("im_stage + ", 1)[1].split(";")[0]
    need(
        text.count(f"constexpr int span440={L.span};") == 1
        and text.count(f"int * tile_x = tile_y + {L.right};") == 1,
        "wrong slab geometry",
    )
    tags = (
        """
    static int base(int kb0) {
        (void)kb0;
        constexpr int J=width, span440=span;
        return """
        + expr
        + ";\n    }\n"
    )
    items = ",".join(
        f"{{{ACTIONS.index(op)},{k},{slot}}}" for op, k, slot in config["steps"]
    )
    header = f"""struct Trace_{arm} {{
    static constexpr int width={L.width},pitch={L.pitch},slots={L.slots},span={L.span};
    static constexpr int allocation={path.allocation},fences={config["barriers"]},lead={config["potential_overlap"]};
    static constexpr bool packed={str(parent[3] == "h").lower()};
    static constexpr Action441 program[]={{{items}}};
"""
    return header + _devices(text) + _movement(text) + _operand(text) + tags + "};\n"


def _bundle(parent, headers, decode, template, body):
    cpp = _frame(template, body)
    selectors = []
    need(
        parent in gen.choose.CHOICE and set(headers) == set(gen.ARMS),
        "missing treatment",
    )
    for arm in gen.ARMS:
        decode += _stage(headers[arm].decode("ascii"), arm, parent)
        selectors.append(
            f'    if(!std::strcmp(argv[1],"{arm}")) dispatch=project441<Trace_{arm}>;'
        )
    return once(cpp, "    // IM441_SELECT", "\n".join(selectors)).encode(
        "ascii"
    ), decode.encode("ascii")


def program(stock, raw, attestation, design, template, body):
    headers = gen.program(stock, raw, attestation, design)
    decode = earlier.host.old.decode(
        earlier.host.gen.planner.CONTROL, earlier.host.gen.base.planner.plan(raw)
    )
    return _bundle(
        design["selection"]["for_followup_only"], headers, decode, template, body
    )
