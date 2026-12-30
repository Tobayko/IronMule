"""Lower a signed, typed staging program to a single offline translation unit.

The coefficient owner, rounding sequence and header readers come from
one completed matrix-load parent. There is no expression from the plan
in the C++ except values derived again from the finite program grammar.
"""

from ironmule import tile_flow as flow
from ironmule import tile_pipeline as plan
from ironmule._experience_store import encode, sha

from . import dream_warp433 as previous
from . import dream_warp438_decision as choose
from .dream_match import need

MARKER = "IRONMULE_PIPELINE440_OFFLINE"
ARMS = tuple(
    f"j{width}{style}{phase}"
    for width in (8, 16)
    for style in "px"
    for phase in ((0, 1, 2, 3, 4) if width == 8 else (0, 4))
)
once = previous.once
PITCH = "IM275_FN int im275_q(int r, int v) { return 52 * r + 4 * v; }"
REPEAT = "    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {"
GATHER = "                float2 gathered433[2];"
SYNC = '        asm volatile("cp.async.wait_group 0;" ::: "memory");\n        __syncthreads();'
X_ADDRESS = "    int * tile_y = im_stage + J;\n    int * tile_x = tile_y + 576;"


def name(arm):
    need(type(arm) is str and arm in ARMS, "unbound arm")
    return "im_pipe440_" + arm


def path(arm):
    name(arm)
    width = 16 if arm.startswith("j16") else 8
    phase = int(arm[-1])
    v = arm[-2] == "x"
    local = plan.Layout(width, 32 if v else 36, 7 if v else 0, 1 if phase < 2 else 2)
    return flow.Path(local, flow.STATES[phase])


def symbol(arm):
    identifier = name(arm)
    width = path(arm).local.width
    base = previous.symbol("lxmf0")
    return once(
        base, "16im_warp433_lxmf0ILi8E", f"{len(identifier)}{identifier}ILi{width}E"
    )


def _q(layout):
    idx = "v" if not layout.mask else "(v ^ (r & 7))"
    return (
        "IM275_FN int im275_q(int r, int v) { return "
        + str(layout.pitch)
        + " * r + 4 * "
        + idx
        + "; }"
    )


def _copy(layout, x):
    # Outside the last iteration prefetch a whole group. The ignored-source
    # pointer is the start of the right plane, never the first omitted vector.
    y = r"""
IM275_FN void im440_issue(
        const char *x, const char *x_gate, int offset_x, const int *y,
        int ncols_y, int tile_y_j_sup, int stride_row_x, int kb0, int *tile_y) {
    constexpr int width440=WIDTH440;
    constexpr int sz=36;
    int *tile_x=tile_y+72*width440;
    const int v = threadIdx.y * 32 + threadIdx.x;
    if (v < 144) {
#pragma unroll
        for (int panel=0; panel<width440/8; ++panel) {
            const int part = v / 72;
            const int col = v % 72 + panel*72;
            const int valid = col < 9 * tile_y_j_sup;
            const int * src = y + ncols_y * (2 * kb0 + part) * sz + (valid ? 4 * col : 0);
            int * target = tile_y + part*width440*sz + 4*col;
            const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(target));
            asm volatile("{ .reg .pred dead;\n\t"
                         "setp.eq.s32 dead, %2, 0;\n\t"
                         "cp.async.cg.shared.global [%0], [%1], 16, dead;\n\t}"
                         :: "r"(addr), "l"(src), "r"(valid) : "memory");
        }
    }
"""
    return once(y, "WIDTH440", str(layout.width)) + x + "\n}\n"


def _consume(reduction, width):
    # Retain exactly one x matrix and both broadcasts per group.
    # B and C have one register tile for each eight-column stripe.
    if width == 8:
        return reduction
    need(width == 16, "wrong shape")
    read = reduction.index("            const unsigned i411=")
    begin = reduction.index("#pragma unroll\n            for(int high", read)
    right = reduction[read:begin]
    right = once(right, "288*(pair/2)", "576*(pair/2)+288*panel")
    right = once(right, "            int words411[4];\n", "")
    need(right.count("words411[") == 4, "missing right tile")
    right = right.replace("words411[", "words411[panel][")
    right = (
        "            int words411[2][4];\n#pragma unroll\n            for(int panel=0; panel<2; ++panel) {\n"
        + right
        + "            }\n"
    )
    high = reduction.index("                B.x[0]=", begin)
    crossing = reduction.index(GATHER, high)
    inner = reduction.index("#pragma unroll", crossing)
    end = reduction.index("\n            }\n        }", inner)
    left = once(
        reduction[begin:high],
        "                const int * slab = tile_y+288*(g/4);\n",
        "",
    )
    left = once(
        left,
        "                tile<8,8,int> B;\n                tile<16,8,int> C;\n",
        "",
    )
    g = reduction[crossing:inner]
    arithmetic = reduction[high:crossing].replace("words411[", "words411[panel][")
    update = reduction[inner:end]
    need(update.count("sum[l]") == 2, "unfamiliar fold")
    update = update.replace("sum[l]", "sum[4*panel+l]")
    stripe = (
        "#pragma unroll\n                for(int panel=0; panel<2; ++panel) {\n"
        "                const int * slab = tile_y+576*(g/4)+288*panel;\n"
        "                tile<8,8,int> B;\n                tile<16,8,int> C;\n"
    )
    return (
        reduction[:read]
        + right
        + left
        + g
        + stripe
        + arithmetic
        + update
        + "\n                }"
        + reduction[end:]
    )


def _schedule(initial, candidate):
    L = candidate.local
    active = L.slots
    slot = "(kb0 & 1)" if active == 2 else "0"
    start = initial.index(REPEAT, initial.index("#undef IM275_FN"))
    stop = initial.index("    }\n\n    if (fixup)", start)
    block = initial[start:stop]
    left = block.index("        const int tid = threadIdx.y*32 + threadIdx.x;")
    pivot = block.index(previous.PIVOT, left) + len(previous.PIVOT)
    reads = block.index(SYNC, pivot) + len(SYNC)
    barrier = block.rindex("        __syncthreads();")
    helper = _copy(L, block[left:pivot])
    header = block[pivot:reads]
    compute = _consume(block[reads:barrier], L.width)

    def issue(k, dst):
        return (
            "im440_issue(x,x_gate,offset_x,y,ncols_y,tile_y_j_sup,stride_row_x,"
            + k
            + ","
            + dst
            + ");"
        )

    before = (
        "\n    constexpr int span440=" + str(L.span) + ";\n"
        "    const int tid=threadIdx.y*32+threadIdx.x;\n"
    )
    if candidate.prefetched:
        before += "    " + issue("kb0_start", "im_stage + J") + "\n"
    body = (
        before
        + REPEAT
        + "\n        int * tile_y = im_stage + J + span440*"
        + slot
        + ";\n        int * tile_x = tile_y + "
        + str(L.right)
        + ";"
    )
    if not candidate.prefetched:
        body += "\n        " + issue("kb0", "tile_y")
    body += header
    if candidate.prefetched:
        body += (
            "\n        if (kb0 + 1 < kb0_stop) {\n            "
            + issue("kb0+1", "im_stage + J + span440*((kb0+1)&1)")
            + "\n        }"
        )
    body += compute
    if candidate.final_fence:
        body += block[barrier:]
    return block, body, helper


def _widen(text):
    # The archived J16 path has 298 rows x 8 experts. Do not copy
    # a J8 approval or extrapolate to new launch dimensions.
    need(text.count("J == 8") == 3, "unexpected J guard")
    text = text.replace("J == 8", "J == 16")
    for a, b in (
        (
            "args.ntj == args.ncols_dst / 8 + 256",
            "args.ntj == args.ncols_dst / 16 + 256",
        ),
        ("args.J_best == 8", "args.J_best == 16"),
        ("nbytes_shared == 40992", "nbytes_shared == 42048"),
        ("args.ncols_dst >= 16 && args.ncols_dst <= 2048", "args.ncols_dst == 2384"),
        ("(args.ncols_dst % 8 == 0)", "(args.ncols_dst % 16 == 0)"),
        ("unexpected J8 depth", "unexpected J16 depth"),
    ):
        text = once(text, a, b)
    return text


def _lower(source, parent, arm):
    need(type(source) is bytes and parent in choose.CHOICE, "unbound input")
    text = source.decode("ascii")
    outer = previous.name(parent)
    local = path(arm)
    start = text.index("#ifdef " + previous.MARKER)
    finish = text.index(
        "        mul_mat_q<type, J, fallback, prec_src1, has_fusion><<<",
        text.rindex("#ifdef " + previous.MARKER),
    )
    base = text[start:finish]
    need(
        text.count(outer) == text.count(previous.MARKER) == 2
        and base.count("im433_owner(") in (3, 5)
        and all(marker not in text for marker in (MARKER, "im440_", name(arm))),
        "unknown predecessor",
    )
    prior, new, helper = _schedule(base, local)
    changed = once(base, prior, new)
    changed = once(changed, PITCH, _q(local.local))
    changed = once(changed, "#undef IM275_FN", helper + "#undef IM275_FN")
    changed = once(changed, X_ADDRESS, "    // Each CTA reads from the active K slot.")
    launch = "<8><<<block_nums_xy_tiling, block_dims, 28960, stream>>>("
    wanted = f"<{local.local.width}><<<block_nums_xy_tiling, block_dims, {local.allocation}, stream>>>("
    changed = once(changed, outer + launch, outer + wanted)
    if local.local.width == 16:
        changed = _widen(changed)
    changed = changed.replace(outer, name(arm)).replace(previous.MARKER, MARKER)
    need(
        changed.count("im440_issue(") == 2 + int(local.prefetched)
        and changed.count("__shfl_sync(") == base.count("__shfl_sync(")
        and changed.count("cp.async.commit_group;") == 1
        and changed.count("cp.async.wait_group 0;") == 1
        and changed.count("ld.global.v4.u32") == 1
        and changed.count(name(arm)) == 2,
        "changed instruction family",
    )
    return once(text, base, changed).encode("ascii")


def input_program(stock, raw, attestation, design):
    # The caller binds the input set to V439 via the evidence manifest.
    # Rebuild the parent from its own original protocol and confirm the digest.
    need(
        encode(design) == encode(choose.next_study(raw, attestation))
        and set(design["isolated_candidates"]) == set(ARMS),
        "unverified timeline plan",
    )
    parent = design["selection"]["for_followup_only"]
    need(parent in choose.CHOICE, "no candidate")
    source = previous.generate(stock, raw, previous.planner.plan(raw), parent)
    info = choose.study.audit.get(raw, "begin433")["sources"][parent]
    need(sha(source) == info["header"], "different preceding CUDA program")
    return parent, source


def program(stock, raw, attestation, design):
    parent, source = input_program(stock, raw, attestation, design)
    table = {}
    for arm in ARMS:
        recipe = design["isolated_candidates"][arm]
        route = path(arm)
        need(
            route.allocation == recipe["allocation"]
            and sha(encode(route.schedule())) == recipe["program"],
            "wrong treatment",
        )
        table[arm] = _lower(source, parent, arm)
    need(len(set(map(sha, table.values()))) == len(ARMS), "repeated header")
    return table
