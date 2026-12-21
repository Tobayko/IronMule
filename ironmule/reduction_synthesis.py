"""Compile a costed partition of row counts into register reduction trees.

The result is an isolated research candidate. Production activation requires
separate end-to-end evidence. The compiler takes only validated integers.
"""
from __future__ import annotations

import math
from statistics import median

from ironmule import reduce_codegen, reduction_policy

WIDTHS = reduction_policy.WIDTHS
ARMS = reduction_policy.ARMS
VOCAB = 248320
BRANCH_PENALTY = .02


def _leaves(threads, parts):
    # Cover short rows with one pass when possible. Bound register pressure.
    return min(8, math.ceil(VOCAB / (threads * parts)))


def plan(grids):
    """Minimum-cost segmentation with a penalty for emitting additional kernels."""
    if type(grids) is not list or not 1 <= len(grids) <= 64:
        raise ValueError("expected one to 64 complete calibration grids")
    observations = [reduction_policy._grid(g) for g in grids]
    costs = []
    for width in WIDTHS:
        times = {arm: median(g[(*arm, width)] for g in observations) for arm in ARMS}
        fastest = min(times.values())
        costs.append({arm: math.log(t) - math.log(fastest) for arm, t in times.items()})
    # Subproblem i covers the lowest i widths. Retain the best whole program,
    # including the option to merge across any number of adjacent widths.
    solutions = [(0., [])]
    for end, width in enumerate(WIDTHS, 1):
        choices = []
        for start, (cost, prefix) in enumerate(solutions):
            for arm in ARMS:
                if prefix and tuple(prefix[-1][1:3]) == arm:
                    continue
                penalty = BRANCH_PENALTY if prefix else 0.
                total = cost + penalty + sum(c[arm] for c in costs[start:end])
                choices.append((total, prefix + [[width, *arm, _leaves(*arm)]]))
        solutions.append(min(choices, key=lambda x: (round(x[0], 12), len(x[1]), x[1])))
    return solutions[-1][1]


def _validate(program):
    if type(program) is not list or not 1 <= len(program) <= len(WIDTHS):
        raise ValueError("invalid reduction program")
    last, previous = 0, None
    for segment in program:
        if type(segment) is not list or len(segment) != 4 or any(type(x) is not int for x in segment):
            raise ValueError("invalid reduction segment")
        width, threads, parts, leaves = segment
        arm = (threads, parts)
        if (width not in WIDTHS or width <= last or arm not in ARMS or arm == previous
                or leaves != _leaves(*arm)):
            raise ValueError("unsafe reduction segment")
        last, previous = width, arm
    if last != WIDTHS[-1]:
        raise ValueError("incomplete reduction program")


def _expression(stride, leaves):
    """Emit coalesced, lane-local loads and a balanced maximum expression DAG."""
    nodes, code = [], []
    for i in range(leaves):
        j = f"(base + {stride * i}u)"
        name = f"key{i}"
        code.append(f"        const im_key {name} = {j} < n ? im_compact_key(row[{j}], {j}) : 0ull;")
        nodes.append(name)
    counter = 0
    while len(nodes) > 1:
        layer = []
        for i in range(0, len(nodes) - 1, 2):
            a, b = nodes[i:i+2]
            name = f"join{counter}"
            code.append(f"        const im_key {name} = {a} > {b} ? {a} : {b};")
            counter += 1
            layer.append(name)
        if len(nodes) % 2:
            layer.append(nodes[-1])
        nodes = layer
    code.append(f"        best = {nodes[0]} > best ? {nodes[0]} : best;")
    return "\n".join(code)


def _kernel(threads, parts, leaves):
    stride = threads * parts
    return f"""
extern "C" __global__ void im_synth_{threads}_{parts}(const float *src, unsigned n, im_key *partial) {{
    __shared__ im_key lanes[{threads // 32}];
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x >> 5;
    const float *row = src + blockIdx.y * n;
    im_key best = 0;
    for (unsigned base = blockIdx.x * {threads}u + threadIdx.x; base < n; base += {stride * leaves}u) {{
{_expression(stride, leaves)}
    }}
    best = im_compact_warp(best);
    if (!lane) lanes[warp] = best;
    __syncthreads();
    if (warp == 0) {{
        best = im_compact_warp(lane < {threads // 32} ? lanes[lane] : 0);
        if (!lane) partial[blockIdx.y * {parts}u + blockIdx.x] = best;
    }}
}}
"""


def device(program):
    """Generate an independent CUDA device translation unit for offline checks."""
    _validate(program)
    base = reduce_codegen._CUDA
    common = base[:base.index("template<int Threads")]
    finish = base[base.index("static __global__ void im_compact_finish"):base.index("static thread_local")]
    finish = finish.replace("static __global__", 'extern "C" __global__').replace("int32_t", "int")
    kernels = sorted({tuple(seg[1:]) for seg in program})
    return (common + "".join(_kernel(*args) for args in kernels) + finish).encode()


def source(program):
    """Emit a host launch tree plus kernels. The lab attaches its fixed oracle."""
    _validate(program)
    branches = []
    for width, threads, parts, _ in program:
        branches.append(f"""    if (rows <= {width}) {{
        im_parts = {parts};
        im_synth_{threads}_{parts}<<<dim3({parts}, rows), {threads}, 0, stream>>>(src, n, partial);
        return true;
    }}""")
    common = reduce_codegen._CUDA
    check = common[common.index("static bool im_compact_run("):common.index('bool ironmule_reduce_cuda(')]
    check = check[:check.rindex('extern "C"')]
    host = """
static thread_local int im_threads = 0, im_parts = 128;
static bool im_compact_start(int, int, const float *src, int rows, int n, im_key *partial, cudaStream_t stream) {
    if (!src || rows < 1 || n < 1 || n > (1<<20)) return false;
""" + "\n".join(branches) + """
    return false;
}
"""
    return device(program) + (host + check).encode()
