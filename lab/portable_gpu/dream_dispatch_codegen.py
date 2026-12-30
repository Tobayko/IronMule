"""Private SM86 diagnostic images only. Keep the four V90 timing workers intact."""

from . import dream_tile_codegen as gen
from .dream_match import need

once = gen.once
MODES = gen.MODES
TAGS = {m: 0x57393000 + i for i, m in enumerate(MODES)}

# No raw pointer escapes the device. Only one thread per CTA records the
# offsets it received. Duplicate submissions cannot overwrite a missing count.
DEVICE = """
struct im91_word {
    unsigned count, epoch, mode, width, expert, lo, hi, x_offset, y_offset, row;
};
static_assert(sizeof(im91_word) == 40, "trace layout");
static __device__ im91_word im91_words[405*8];
static __device__ unsigned im91_epoch;
static __device__ const int * im91_y;
static __device__ float * im91_dst;

static __device__ __forceinline__ void im91_note(
        unsigned width, unsigned expert, unsigned lo, unsigned hi,
        unsigned x_offset, unsigned y_offset, unsigned row) {
    if (threadIdx.x || threadIdx.y || threadIdx.z) return;
    if (blockIdx.x >= 405 || blockIdx.y >= 8 || blockIdx.z) return;
    im91_word & w = im91_words[405 * blockIdx.y + blockIdx.x];
    if (atomicAdd(&w.count, 1u)) return;
    w.epoch = im91_epoch;
    w.mode = MODE_TAG;
    w.width = width;
    w.expert = expert;
    w.lo = lo;
    w.hi = hi;
    w.x_offset = x_offset;
    w.y_offset = y_offset;
    w.row = row;
}
"""

INSIDE = """    if (!threadIdx.x && !threadIdx.y && !threadIdx.z) {
        const unsigned delta = static_cast<unsigned>(y - im91_y);
        im91_note(J, offset_x / 4096, delta / 36, delta / 36 + tile_y_j_sup,
                  offset_x, delta, static_cast<unsigned>(dst - im91_dst));
    }
"""
EMPTY = """    if (tile.col_low == tile.col_high) {
        im91_note(0, tile.expert, tile.col_low, tile.col_high, 0, 0, 0);
        return;
    }"""


def traced(stock, mode):
    need(mode in MODES, "unknown trace mode")
    raw = gen.generate(stock, mode).decode()
    start = raw.index(
        gen._T + "\nstatic __device__ __forceinline__ void im_width_tile("
    )
    end = raw.index(gen._DECL, start)
    kernel = raw[start:end]
    device = DEVICE.replace("MODE_TAG", str(TAGS[mode]) + "u")
    anchor = '    static_assert(!(fixup && has_fusion), "the fused gate/up path does not split K");'
    skip = "    if (tile.col_low == tile.col_high) return;"
    new = device + once(once(kernel, anchor, INSIDE + anchor), skip, EMPTY)
    need(
        once(once(once(new, device, ""), INSIDE, ""), EMPTY, skip) == kernel,
        "not reversible",
    )
    return once(raw, kernel, new).encode()


# Flush on the nonblocking stream before touching module state. Emit every
# record, including the zero capture buffer, in the original launch order.
INIT = """
    const int * origin = reinterpret_cast<const int *>(rhs);
    float * target = base + guard;
    CUDA_CHECK(cudaMemcpyToSymbol(im91_y, &origin, sizeof(origin)));
    CUDA_CHECK(cudaMemcpyToSymbol(im91_dst, &target, sizeof(target)));
    std::vector<im91_word> trace(405*8);
    auto reset_trace = [&](unsigned phase) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const unsigned idx = (im_case * 6 + phase);
        const unsigned key = im_nonce[idx] | (unsigned(im_nonce[idx+7]) << 8) |
                             (unsigned(im_nonce[idx+14]) << 16);
        const unsigned epoch = (key << 8) | (idx+1);
        std::fill(trace.begin(), trace.end(), im91_word{});
        CUDA_CHECK(cudaMemcpyToSymbol(im91_epoch, &epoch, sizeof(epoch)));
        CUDA_CHECK(cudaMemcpyToSymbol(im91_words, trace.data(), sizeof(im91_words)));
        CUDA_CHECK(cudaDeviceSynchronize());
    };
    auto flush_trace = [&](bool executed) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpyFromSymbol(trace.data(), im91_words, sizeof(im91_words)));
        for (const auto & w : trace) require(w.count == unsigned(executed));
        emit(trace.data(), sizeof(im91_words));
    };
    reset_trace(0);
"""

# Host values returned by cudaGraphKernelNodeGetParams are addresses of
# argument values. Compare their representations without dereferencing data
# pointers in the device address space.
BIND = """
    require(params.kernelParams && !params.extra);
    auto bind = [&](unsigned i, const auto & value) {
        require(params.kernelParams[i] &&
                !std::memcmp(params.kernelParams[i], &value, sizeof(value)));
    };
    bind(0, x); bind(1, g); bind(2, rhs); bind(3, map); bind(4, tiles);
    bind(5, target); bind(6, slots); bind(7, args.fusion.glu_op);
    bind(8, args.fusion.glu_limit);
    const unsigned expected[] = {405,8,1,32,8,1,42048};
    require(!std::memcmp(dims, expected, sizeof(expected)));
    emit(&observed, sizeof(observed));
    emit(&im_submissions, sizeof(im_submissions));
"""

REPLAY = """
    table shifted;
    const unsigned shift = 1u + (im_nonce[29+im_case] + im_case*97u) % (columns-1);
    for (unsigned j = 0; j < columns; ++j) shifted[j] = spec[(j+shift)%columns];
    std::vector<int> shuffled = ids;
    for (int j = 0; j < slots; ++j) {
        const int row = ids[j], group = row / 16;
        const int step = 1 + (im_nonce[group % 32] + im_case) % 15;
        shuffled[j] = group * 16 + (row + step) % 16;
    }
    for (unsigned phase = 2; phase <= 5; ++phase) {
        reset_trace(phase);
        const auto & table_now = phase == 3 ? shifted : spec;
        const auto & ids_now = phase == 4 ? shuffled : ids;
        CUDA_CHECK(cudaMemcpyAsync(tiles, table_now.data(), sizeof(spec), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(map, ids_now.data(), ids_now.size()*sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(base, 0xff, bytes, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        flush_trace(true);
        auto result = read_output(base, ids_now, ref);
        for (int j = 0; j < slots; ++j) {
            require(!std::memcmp(&direct[guard + ids[j]*rows],
                                 &result[guard + ids_now[j]*rows], rows*sizeof(float)));
        }
        emit(result.data()+guard, outputs*sizeof(float));
    }
    require(im_submissions == 2);
    ++im_case;
"""


def program(mode):
    need(mode in MODES, "unknown diagnostic")
    text = gen.program(mode).decode()
    # Do not let an old timed reader accept a diagnostic output.
    key = "        emit(prop.uuid.bytes, 16);"
    text = once(
        text,
        key,
        key
        + """
        const unsigned version = 0x57443131;
        emit(&version, sizeof(version));
        emit(im_nonce, sizeof(im_nonce));""",
    )
    anchor = "    args.fusion.glu_op = GGML_GLU_OP_SWIGLU;"
    text = once(text, anchor, anchor + INIT)
    anchor = "    auto direct = read_output(base, ids, ref);"
    text = once(
        text,
        anchor,
        anchor
        + """
    flush_trace(true);
    emit(direct.data()+guard, outputs*sizeof(float));
    reset_trace(1);""",
    )
    anchor = "    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));"
    text = once(text, anchor, anchor + "\n    flush_trace(false);")
    anchor = "    emit(dims, sizeof(dims));"
    text = once(text, anchor, BIND + anchor)
    anchor = "    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));"
    start = text.index(anchor) + len(anchor)
    end = text.index("    CUDA_CHECK(cudaGraphExecDestroy(exec));", start)
    text = text[:start] + REPLAY + text[end:]
    need(
        "cudaEvent" not in text
        and "emit(times" not in text
        and text.count("cudaGraphLaunch(") == 1
        and text.count("invoke(ctx, args, stream)") == 2,
        "unscoped diagnostic",
    )
    return text.encode()
