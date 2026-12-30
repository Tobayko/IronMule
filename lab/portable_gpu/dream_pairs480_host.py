"""Independent invariants and C++20 address projection for offline pairs."""

import struct
from pathlib import Path

from ironmule import expert_tiles
from ironmule._experience_store import sha

from .dream_match import need

PINS = {
    "untagged": "11021543682099fdc7e4dfc1b22c00bb6192ddf386f5613ef30af0a9db796f3b",
    "tagged": "7923082fa8afa9affebef3f2f50b0bb0761664f1c0aad92c98aa302943a3245e",
    "ap": "78410fe0384ee76c14c6cedc311f3b42a6f870fb4afed99f385a3913265803a9",
    "wp": "b2f2a46ae0bf989ce99d29c27dbcae9ae2334a48de6cf056f42eae0b3fea91dc",
    "tp": "8a9a5c0a569b821f813b09148d63be4632e831564cdecd9f5f50f9c59f63da11",
    "ag": "9877cb8c3aba19f14c64f64a69d9c30f7d531765304e509379ec0d7b61276b1e",
    "wg": "534f9de881875c8dd14082c10712b81ba631d240e1c3e01e7f00bc0f2514b3be",
    "tg": "8aef6dbf32d1f694169f7511ca7b211432dc251831d9358e63af28cd83180816",
}
PARENT = "cea1da210d9e24145356ecb24db94d65a5fd02bdc3be8a27f19c1137515c95c2"
HARNESS = "529247b20abe038a57ab3631a0c5220688e51387abdb8df87a399bf8b6fa8236"


def exact(text, phrase, n=1):
    need(text.count(phrase) == n, "invalid paired address projection")


def block(text, start, end):
    exact(text, start)
    left = text.index(start)
    right = text.index(end, left + len(start))
    return text[left:right]


def inspect(old, body, arm):
    need(
        type(arm) is str and arm in PINS and type(body) is bytes and sha(old) == PARENT,
        "invalid study",
    )
    s = body.decode("utf8")
    if arm in ("untagged", "tagged"):
        exact(s, "tile_spec[", 2)
        exact(s, "/*padding =*/ 0", 2 if arm == "untagged" else 0)
        exact(s, "im480_tag(nex_prev,n_dumped,col_low)", 2 if arm == "tagged" else 0)
    else:
        grouped = arm.endswith("g")
        times = 1 + int(grouped)
        parent = old.decode("utf8")
        name = "im_pairs480_" + arm
        exact(s, name, 2)
        exact(s, "IRONMULE_PAIRS480_OFFLINE", 2)
        exact(s, "block_dims, 18720, stream>>>")
        exact(s, "    if (tile.col_low == tile.col_high) return;")
        exact(s, "if (code480)", int(grouped))
        exact(s, 'asm volatile("" :: "r"(code480)', int(not grouped))
        exact(s, "im480_find(specs,tile,ncols/8)", int(arm[0] != "t"))
        exact(s, "__shfl_sync(0xffffffffu,leader480,0,32)", int(arm[0] == "w"))
        exact(s, "im480_read(tile,ncols)", int(arm[0] == "t"))
        exact(s, "cp.async.commit_group;", times)
        exact(s, "cp.async.wait_group 0;", 2 * times)
        exact(
            s,
            "for (int index459=kb0_start; index459<kb0_stop; index459+=2*blocks_per_iter)",
            times,
        )
        exact(s, "sum[l] += dm.x*ds.x*C.x[l];", 2 * times)
        exact(s, "sum[l] += dm.y*ds.y;", 2 * times)
        exact(s, "mma(C,A,B);", 2 * times)
        exact(
            s, "ggml_cuda_op_glu_single(glu_op,sum[l+2],sum[l],glu_limit)", int(grouped)
        )
        exact(s, "im418_writer(im480_tid(tid))", 2 * int(grouped))
        exact(s, "im275_fragment(im480_warp(threadIdx.y),", 2 * int(grouped))
        # Entire original compute function, single call and fallback remain intact.
        single = block(
            parent,
            "static __device__ __forceinline__ void im275_process(",
            "#endif\ntemplate<int J>",
        )
        exact(s, single)
        single = block(
            parent,
            "    if (threadIdx.y == 0 && threadIdx.x < live) {",
            "#else\n    NO_DEVICE_CODE;",
        )
        exact(s, single)
        tail = parent[parent.index("struct mmq_args {") :]
        need(
            s.endswith(
                tail.replace(
                    "IRONMULE_SLOTS459_OFFLINE", "IRONMULE_PAIRS480_OFFLINE"
                ).replace("im_slots459_pj8x0", name)
            ),
            "different dispatch",
        )
        if grouped:
            for phrase in (
                "im_stage+16;",
                "base480+1152;",
                "base480+576*im480_panel(threadIdx.y);",
                "im480_issue(x,x_gate,offset_x,y,ncols_y,tile_y_j_sup,stride_row_x,kb0,base480);",
            ):
                exact(s, phrase, 2)
            exact(s, "ids[low480+threadIdx.x]")
            exact(s, "int *tile_x=tile_y+1152;")
            exact(s, "step<2; ++step)")
            exact(s, "const int part=tid/72, col=tid%72;")
            exact(s, "x, gate, x480, y+low480*36, im_dst, dst+row480, nullptr,")
            exact(s, "const int i=im480_out(warp480,tile<16,8,int>::get_i(l));")
            exact(s, "ids_dst[im480_id(warp480,j)]")
    need(sha(body) == PINS[arm], "different kernel source")
    return s


def functions(old, units):
    """Use the issued descriptor loop and helper definitions verbatim.

    The only indexing instrumentation is a checked table view with
    a read counter. The separate scalar oracle in the harness never
    calls the Python map implementation or reuses its decisions.
    """
    need(set(units) == set(PINS), "missing unit")
    rows = {a: inspect(old, units[a], a) for a in PINS}
    writer = rows["tagged"]
    reader = rows["wg"]
    producer = block(writer, "static __device__ __forceinline__ int im480_tag(", "\n}")
    body = block(writer, "    bool tag480=false;", "\n}")
    logic = block(reader, "IM275_FN int im480_find(", "IM275_FN int im480_row(")
    geometry = block(reader, "IM275_FN int im480_row(", "IM275_FN void im480_issue(")
    tag = block(rows["tg"], "IM275_FN int im480_read(", "IM275_FN int im480_row(")
    operations = block(reader, "IM275_FN int im275_q(", "IM275_FN void im440_issue(")
    exact(logic, "const ggml_cuda_mm_id_tile_spec *specs")
    for a in ("ag", "tg"):
        exact(rows[a], geometry)
    for a in ("ap", "ag", "wp"):
        exact(rows[a], logic.strip())
    exact(rows["tp"], tag.strip())
    aa = reader.index("const unsigned v411=")
    ay = reader[aa : reader.index("const unsigned right=", aa)]
    exact(reader, ay, 4)
    code = (
        producer.replace("static __device__ __forceinline__", "static inline")
        + "\n}\n"
        + """
template<int n_expert_used_template> static void write480(
        Table &tile_spec, int n_tokens, int width, int nchannels_y, bool write_inverse,
        int blocks, int expert, int nex_prev, int n_dumped) {
    const int n_expert_used_var=8;
    const int n_expert_used=n_expert_used_template==0?n_expert_used_var:n_expert_used_template;
    const Width tile_width{width};
    const Grid gridDim{blocks};
"""
        + body
        + "\n}\n"
    )
    code += (
        "\n#define IM275_FN static inline\n"
        + operations
        + tag
        + logic.replace("const ggml_cuda_mm_id_tile_spec *specs", "Input &specs")
        + geometry
    )
    code += (
        "\n#undef IM275_FN\nstatic int address480(unsigned lane,int pair) {\n    "
        + ay
        + "return int(i411);\n}\n"
    )
    return code.encode("ascii")


def program(old, units):
    cpp = Path(__file__).with_name("dream_pairs480.cpp").read_bytes()
    need(sha(cpp) == HARNESS, "changed address harness")
    return cpp, functions(old, units)


def vectors(rows):
    need(0 < len(rows) <= 2048, "empty address panel")
    need(all(2 <= expert_tiles.size(row) <= 256 for row in rows), "wrong J")
    return struct.pack("<I", len(rows)) + b"".join(
        struct.pack("<256i", *x) for x in rows
    )


def expect(rows):
    """Predict totals without mirroring the C++ partner probe."""
    vectors(rows)

    def cases():
        for count in range(257):
            for prefix in range(16):
                full, last = divmod(2048 - count - prefix, 256)
                yield [prefix, count, *([256] * full), last]
        for n in range(2, 257):
            low, high = divmod(8 * n, 256)
            yield [low + int(e < high) for e in range(256)]
            yield [n] * 8
            cycle = [0] * 256
            for i in range(8 * n):
                cycle[(i * 197 + (i // 8) * 61) % 256] += 1
            yield cycle
        yield from rows

    total = active = pairs = cells = ids = tails = 0
    for case in cases():
        total += 1
        n = sum(case) // 8
        cells += n + 256
        slots = sum((x + 7) // 8 for x in case)
        active += slots
        tails += slots - n
        pairs += sum(((x + 7) // 8) // 2 for x in case)
        # Each grouped interval is read by two halves.
        ids += sum(
            x + (x - 8 if x > 8 and ((x + 7) // 8) % 2 else x if x > 8 else 0)
            for x in case
        )
    return {
        "tables": total,
        "vectors": len(rows),
        "cells": cells,
        "active": active,
        "pairs": pairs,
        "tail": tails,
        "unique": active - 2 * pairs,
        "ids": ids,
        "max_refs": 2,
        "addresses": sum(8 + n + 1152 + 2048 for n in range(1, 9)) * 8 * 16 * 3,
        "scatter": sum((8 + n) * 512 for n in range(1, 9)),
    }
