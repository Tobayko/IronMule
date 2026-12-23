"""Generate bounded SM86 MoE kernel variants in a pinned private llama.cpp tree."""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import tempfile
from pathlib import Path

from .wave_policy import COLUMNS

TARGET = Path("ggml/src/ggml-cuda")
PINS = {
    "mmq.cu": "eea6ee27bbab8d2fe85f6738231127519e72985f93c0c5a3be914e7b14ecef25",
    "mmvq.cu": "94aedf27f799cf3278844bea52a50bd4291706cff881b3001786f12165c336ad",
}
TILES = (0, 16, 24, 32, 48, 64)
STRIPES = (0, 8, 32, 128)
# 16 is only a per-column choice. Scalar evolution and unmeasured columns
# keep their original dispatch. Retain the old screen for interrupted builds.
_PREVIOUS_MAP_STRIPES = (0, 8, 32)
MAP_STRIPES = (0, 8, 16, 32)
ROWS = (1, 2, 4)
SCREEN_ENV = ("IRONMULE_MOE_TILE", "IRONMULE_MOE_STRIPE", "IRONMULE_MOE_ROWS")
_FIELDS = {"tile": TILES, "stripe": STRIPES, "rows": ROWS, "graph": (0, 1), "packed": (0, 1), "ordered": (0, 1)}
TIMING_FIELDS = {"triple": (0, 1), "burst": (0, 1), "gather": (0, 2, 4)}
_ATTEST = '\nextern "C" __attribute__((visibility("default"))) const char *ironmule_strategy_json() {\n    return R"im(%s)im";\n}\n'
_TARGET_TYPES = "GGML_TYPE_Q4_K", "GGML_TYPE_Q5_K", "GGML_TYPE_Q6_K"
_ENV_HELPER = """
#include <cstdio>
#include <cstdlib>
#include <cstring>

template <size_t N>
static int ironmule_moe_option(const char * name, const int (&allowed)[N], int fallback) {
    const char * text = std::getenv(name);
    if (text) {
        for (int value : allowed) {
            char number[8];
            std::snprintf(number, sizeof(number), "%d", value);
            if (std::strcmp(text, number) == 0) {
                return value;
            }
        }
    }
    return fallback;
}
"""


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError("pinned MoE source anchor changed")
    return source.replace(old, new)


def _option(name, value, allowed, fallback, indent):
    if value is not None:
        return f"const int {name} = {value};"
    options = ", ".join(map(str, allowed))
    return (f"static constexpr int {name}_options[] = {{{options}}};\n{indent}"
            f'static const int {name} = ironmule_moe_option("IRONMULE_MOE_{name.upper()}", {name}_options, {fallback});')


def _target(variable):
    return " || ".join(f"{variable} == {name}" for name in _TARGET_TYPES)


def _mmq(stock, plan):
    if plan is None:
        return stock
    screen = plan == "screen"
    tile = None if screen else plan["tile"]
    source = stock.decode()
    if tile != 0:
        source = _replace(source, "#include <cstdint>\n",
                          "#include <algorithm>\n#include <cstdint>\n" + (_ENV_HELPER if screen else ""))
        option = _option("tile", tile, TILES, 0, "                ")
        anchor = "            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;"
        source = _replace(source, anchor, anchor + f"""
            if (cc == GGML_CUDA_CC_AMPERE_GA10X && ne12 >= 25 &&
                    ({_target("src0->type")})) {{
                {option}
                ncols_opt = std::max<int64_t>(ncols_opt, tile);
            }}""")
    if not screen:
        source += _ATTEST % json.dumps(plan, sort_keys=True, separators=(",", ":"))
    return source.encode()


_WIDTH_COUNTER = """
static __device__ unsigned long long im_striped_calls[9] = {};

extern "C" __attribute__((visibility("default"))) int ironmule_striped_calls(unsigned long long * out) {
    return out && cudaMemcpyFromSymbol(out, im_striped_calls, sizeof(im_striped_calls)) == cudaSuccess;
}
"""
_WIDTH_COUNT = """
        if (gridDim.z > 1 && ncols_dst <= 8 &&
                (blockIdx.x | blockIdx.y | blockIdx.z | threadIdx.x | threadIdx.y | threadIdx.z) == 0u) {
            atomicAdd(&im_striped_calls[ncols_dst], 1ULL);
        }"""


def validate_map(mapping, *, dual):
    allowed = MAP_STRIPES if dual is True else _PREVIOUS_MAP_STRIPES
    if (type(mapping) is not list or len(mapping) != len(COLUMNS)
            or any(type(n) is not int or n not in allowed for n in mapping) or not any(mapping)):
        raise ValueError("invalid column-specific CUDA plan")


def _width_function(mapping, options=MAP_STRIPES):
    """One implementation is used by the CUDA launcher and by host-only link checks."""
    if mapping is None:
        return ""
    body = []
    for i, width in enumerate(COLUMNS):
        if mapping == "screen":
            body.append("    " + _option(f"stripe_{width}", None, options, 0, "    "))
            value = f"stripe_{width}"
        else:
            value = mapping[i]
        body.append(f"    if (columns == {width}) return {value};")
    marker = "ironmule.columns.v1=" + json.dumps(mapping, separators=(",", ":"))
    return ('extern "C" __attribute__((visibility("default"))) const char * ironmule_mmvq_policy() {\n'
            '    return R"im(' + marker + ')im";\n}\n'
            'extern "C" __attribute__((visibility("default"))) int ironmule_width_stripe(int columns) {\n'
            + "\n".join(body) + "\n    return 0;\n}\n")


def scalar_plan(plan):
    """Only the new front-wave candidates can opt into device telemetry."""
    if type(plan) is not dict or any(type(v) is not int for v in plan.values()):
        return False
    return plan.get("rows") in (1, 4) and plan == {
        "stripe": 8, "rows": plan["rows"], "packed": 1, "burst": 1, "graph": 0,
        "tile": 0, "triple": 0, "gather": 0, "ordered": 0,
    }


_SCALAR_COUNTER = """
static __device__ unsigned long long im_scalar_calls[9] = {};

extern "C" __attribute__((visibility("default"))) int ironmule_scalar_mmvq_calls(unsigned long long * out) {
    return out && cudaMemcpyFromSymbol(out, im_scalar_calls, sizeof(im_scalar_calls)) == cudaSuccess ? %d : 0;
}
"""

# One increment per striped execution, including CUDA graph replays. A
# single-slice fallback is never evidence for this grid. Bin 0 flags faults.
_SCALAR_COUNT = """
        static_assert(c_rows_per_block == %d, "wrong MMVQ rows");
        if (gridDim.z > 1 &&
                (blockIdx.x | blockIdx.y | blockIdx.z | threadIdx.x | threadIdx.y | threadIdx.z) == 0u) {
            constexpr uint32_t step = 8 * c_rows_per_block;
            const bool valid = gridDim.x == 8 && nrows_x > step &&
                    gridDim.z == 1 + (nrows_x - 1) / step &&
                    ncols_dst >= 2 && ncols_dst <= 8 && blockDim.y == ncols_dst;
            atomicAdd(&im_scalar_calls[valid ? ncols_dst : 0], 1ULL);
        }"""


def _mmvq(stock, stripe, rows, mapping=None, *, options=MAP_STRIPES, scalar=False):
    if scalar and (mapping is not None or stripe != 8 or rows not in (1, 4)):
        raise ValueError("unbound scalar MMVQ grid")
    if (stripe, rows) == (0, 2) and mapping is None:
        return stock
    source = stock.decode()
    if stripe is None:
        source = _replace(source, "#include <type_traits>\n", "#include <type_traits>\n" + _ENV_HELPER)
    begin = source.index("// Dedicated MoE multi-token kernel.")
    end = source.index("template<ggml_type type>\nstatic std::pair<dim3, dim3> calc_launch_params", begin)
    kernel = source[begin:end]
    kernel = _replace(kernel, "bool has_fusion = false>", "bool has_fusion = false, bool ironmule_layout = false>")
    kernel = _replace(kernel, "    const int      row0        = c_rows_per_block*blockIdx.x;", """    // X is the row block inside a stripe, Y the expert slot, Z the stripe.
    const uint32_t row_block = blockIdx.x + (ironmule_layout ? blockIdx.z*gridDim.x : 0);
    const int row0 = c_rows_per_block*row_block;
    if constexpr (ironmule_layout) {
        if (uint32_t(row0) >= nrows_x) {
            return;
        }
    }""")
    if scalar:
        kernel = (_SCALAR_COUNTER % rows) + _replace(
            kernel, "    if constexpr (ironmule_layout) {",
            "    if constexpr (ironmule_layout) {" + (_SCALAR_COUNT % rows))
    if mapping is not None:
        kernel = _WIDTH_COUNTER + _width_function(mapping, options) + _replace(
            kernel, "    if constexpr (ironmule_layout) {",
            "    if constexpr (ironmule_layout) {" + _WIDTH_COUNT)
    start = kernel.index("            tmp[i] += vec_dot_q_cuda(")
    stop = kernel.index("\n        }", start)
    accumulation = kernel[start:stop]
    kernel = kernel[:start] + """            if (!ironmule_layout || uint32_t(row0 + i) < nrows_x) {
""" + "\n".join("    " + line for line in accumulation.splitlines()) + "\n            }" + kernel[stop:]
    source = source[:begin] + kernel + source[end:]

    begin = source.index("template <ggml_type type>\nstatic void mul_mat_vec_q_moe_launch(")
    end = source.index("template <ggml_type type>\nstatic void mul_mat_vec_q_switch_ncols_dst(", begin)
    launcher = source[begin:end]
    launcher = _replace(launcher, "template <ggml_type type>",
                        "template <ggml_type type, int rows_per_block = 2, bool ironmule_layout = false>")
    launcher = _replace(launcher, """        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning""",
                        """        const int warp_size, const int nchannels_dst, cudaStream_t stream, const int stripe = 0) {
""".rstrip())
    launcher = _replace(launcher, "    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));", """    const unsigned int channels = nchannels_dst + (fusion.shared_up != nullptr);
    dim3 block_nums(nblocks_rows, channels);
    if constexpr (ironmule_layout) {
        // Preserve the unstriped grid if grid-z would exceed CUDA's bound.
        if (stripe > 0 && nblocks_rows > stripe && (nblocks_rows + stripe - 1) / stripe <= 65535) {
            block_nums = dim3(stripe, channels, (nblocks_rows + stripe - 1) / stripe);
        }
    }""")
    launcher = _replace(launcher, "mul_mat_vec_q_moe<type, rows_per_block, true>",
                        "mul_mat_vec_q_moe<type, rows_per_block, true, ironmule_layout>")
    launcher = _replace(launcher, "mul_mat_vec_q_moe<type, rows_per_block, false>",
                        "mul_mat_vec_q_moe<type, rows_per_block, false, ironmule_layout>")
    source = source[:begin] + launcher + source[end:]

    def launch(count, indent):
        return "\n".join(indent + line for line in f"""mul_mat_vec_q_moe_launch<type, {count}, true>(
    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
    stride_row_x, stride_col_y, stride_col_dst,
    stride_channel_x, stride_channel_y, stride_channel_dst,
    ncols_dst, ids_stride, warp_size, nchannels_dst, stream, stripe);
return;""".splitlines())

    stripe_option = _option("stripe", stripe, STRIPES, 0, "                ")
    if mapping == "screen":
        stripe_option = stripe_option.replace("int stripe =", "int default_stripe =")
        stripe_option += ("\n                const int stripe = default_stripe ? default_stripe : "
                          "ironmule_width_stripe(ncols_dst);")
    elif mapping is not None:
        stripe_option = "const int stripe = ironmule_width_stripe(ncols_dst);"
    if rows is None:
        row_option = _option("rows", None, ROWS, 2, "                ")
        dispatch = f"""                {row_option}
                if (stripe != 0 || rows != 2) {{
                    switch (rows) {{
                    case 1:
{launch(1, "                        ")}
                    case 4:
{launch(4, "                        ")}
                    default:
{launch(2, "                        ")}
                    }}
                }}"""
    elif mapping is not None:
        dispatch = ("                if (stripe != 0) {\n" + launch(rows, "                    ")
                    + "\n                }")
    else:
        dispatch = launch(rows, "                ")

    anchor = "        // Multi-token MUL_MAT_ID path - dedicated MoE kernel\n"
    return _replace(source, anchor, anchor + f"""        if constexpr ({_target("type")}) {{
            if (ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_AMPERE_GA10X) {{
                {stripe_option}
{dispatch}
            }}
        }}
""").encode()


def _plan(plan):
    if plan is None or (type(plan) is str and plan == "screen"):
        return plan
    layout = None
    if type(plan) is dict and "layout" in plan:
        from . import layout_policy

        plan = dict(plan)
        layout = plan.pop("layout")
        layout_policy.validate(layout)
        if plan.get("tile") != 0 or plan.get("triple") != 0:
            raise ValueError("layout requires native tile width and paired prefill")
    lead = None
    if type(plan) is dict and "lead" in plan:
        lead = plan.pop("lead")
        if (layout is None or "short" in plan or type(lead) is not int or lead not in (1, 2, 3)
                or lead == 3 and "short_bits" not in layout):
            raise ValueError("lead admission requires a paired layout")
    short = None
    if type(plan) is dict and "short" in plan:
        if layout is None:
            raise ValueError("short rectangles require a paired layout")
        short = plan.pop("short")
        if type(short) is not int or short not in (3, 4):
            raise ValueError("invalid short prefill cap")
    mapping = None
    if type(plan) is dict and "stripe_map" in plan:
        plan = dict(plan)
        mapping = plan.pop("stripe_map")
        if layout is None or plan.get("stripe") != 0 or plan.get("rows") != 2:
            raise ValueError("invalid column-specific CUDA plan")
        validate_map(mapping, dual=layout.get("dual"))
    bins = None
    if type(plan) is dict and "bins" in plan:
        bins = plan.get("bins")
        if (type(bins) is not int or bins != 1 or mapping is None or layout.get("dual") is not True
                or short is not None or lead is not None):
            raise ValueError("fixed bins require a dual map without short or lead admission")
        plan.pop("bins")
    waits = None
    if type(plan) is dict and "gather_map" in plan:
        from . import arrival_policy

        if layout is None:
            raise ValueError("queue wait map requires a paired layout")
        waits = plan.pop("gather_map")
        arrival_policy.validate(waits, plan.get("gather"))
    cohort = None
    if type(plan) is dict and "cohort" in plan:
        cohort = plan["cohort"]
        if (type(cohort) is not int or cohort not in range(5, 9) or mapping is None
                or layout.get("dual") is not True or waits is None
                or any(mode is not None for mode in (short, lead, bins))):
            raise ValueError("staggered cohort requires paired dual maps without short, lead or bins")
        plan.pop("cohort")
    join = None
    if type(plan) is dict and "join" in plan:
        join = plan["join"]
        if (type(join) is not int or join != 1 or mapping is None or layout.get("dual") is not True
                or waits is None or plan.get("triple") != 0
                or any(mode is not None for mode in (short, lead, bins, cohort))):
            raise ValueError("first decode join requires unmodified paired admission and dual maps")
        plan.pop("join")
    odd = None
    if type(plan) is dict and "odd_triple" in plan:
        plan = dict(plan)
        odd = plan.pop("odd_triple")
        if (type(odd) is not int or odd != 1 or layout is None or layout.get("dual") is not True
                or "short_bits" not in layout or mapping is None or plan.get("triple") != 0
                or any(mode is not None for mode in (short, lead, bins, cohort, join))):
            raise ValueError("odd triple requires an otherwise paired dual layout")
    fields = _FIELDS
    if type(plan) is dict and TIMING_FIELDS.keys() & plan.keys():
        fields = {**_FIELDS, **TIMING_FIELDS}
        if fields.keys() != plan.keys():
            raise ValueError("incomplete latency strategy")
    if type(plan) is not dict or not {"tile", "stripe"} <= plan.keys() <= fields.keys():
        raise ValueError("invalid MoE plan")
    full = {"rows": 2, "graph": 0, "packed": 0, "ordered": 0, **plan}
    if any(type(full[key]) is not int or full[key] not in allowed for key, allowed in fields.items()):
        raise ValueError("MoE plan is out of bounds")
    if layout is not None:
        full["layout"] = layout
    if mapping is not None:
        full["stripe_map"] = mapping
    if bins is not None:
        full["bins"] = bins
    if waits is not None:
        full["gather_map"] = waits
    if cohort is not None:
        full["cohort"] = cohort
    if join is not None:
        full["join"] = join
    if odd is not None:
        full["odd_triple"] = odd
    if lead is not None:
        full["lead"] = lead
    if short is not None:
        full["short"] = short
    return full


def _known_mmq(stock, data):
    if data == stock or data == _mmq(stock, "screen"):
        return True
    match = re.search(rb'return R"im\((\{[^\n]*\})\)im";\n\}\n\Z', data)
    if not match:
        return False
    try:
        return data == _mmq(stock, _plan(json.loads(match[1])))
    except (ValueError, TypeError):
        return False


def _write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        staging = Path(out.name)
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
            os.replace(staging, path)
        finally:
            staging.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def patch(tree, plan, *, scalar=False):
    """Apply a verified variant and return the resulting SHA-256 digests, or restore with None."""
    plan = _plan(plan)
    if type(scalar) is not bool or scalar and not scalar_plan(plan):
        raise ValueError("unbound scalar MMVQ telemetry")
    stripe, rows = (None, None) if plan == "screen" else (
        (0, 2) if plan is None else (plan["stripe"], plan["rows"]))
    mapping = "screen" if plan == "screen" else (plan or {}).get("stripe_map")
    sources = {}
    for name, pin in PINS.items():
        path = Path(tree) / TARGET / name
        backup = path.with_suffix(path.suffix + ".ironmule-moe.stock")
        data = path.read_bytes()
        stock = backup.read_bytes() if backup.exists() else data
        if _sha(stock) != pin:
            raise ValueError(f"unexpected stock MoE source: {name}")
        if name == "mmq.cu":
            known = _known_mmq(stock, data)
            target = _mmq(stock, plan)
        else:
            variants = [*itertools.product(STRIPES, ROWS), (None, None)]
            known = data == stock or any(data == _mmvq(stock, *variant) for variant in variants)
            if not known:
                # Recovery recognizes only exact output of this bounded generator.
                known = (any(data == _mmvq(stock, 8, n, scalar=True) for n in (1, 4)) or
                         data == _mmvq(stock, None, None, "screen") or
                         data == _mmvq(stock, None, None, "screen", options=_PREVIOUS_MAP_STRIPES) or
                         any(data == _mmvq(stock, 0, 2, list(m))
                             for m in itertools.product(MAP_STRIPES, repeat=len(COLUMNS)) if any(m)))
            target = _mmvq(stock, stripe, rows, mapping, scalar=scalar)
        if not known:
            raise ValueError(f"unexpected modified MoE source: {name}")
        sources[name] = (path, backup, data, stock, target)

    for path, backup, data, stock, target in sources.values():
        if target != stock and not backup.exists():
            _write(backup, stock)
        if target != data:
            _write(path, target)
    return {name: _sha(entry[-1]) for name, entry in sources.items()}
