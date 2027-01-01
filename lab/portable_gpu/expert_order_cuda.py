"""Generate a private SM86 MoE table producer with contiguous expert runs.

Only the two descriptor write indices change. The source loader admits the
pinned upstream files. This module has no driver, linker or launch interface.
"""

from __future__ import annotations

from ironmule._experience_store import sha

from . import dream_mapper159 as scalar
from . import layout_lab
from .dream_match import need

PRODUCER = "src/ggml-cuda/mmid.cu"
DISPATCH = "src/ggml-cuda/mmq.cu"
HOST = "eea6ee27bbab8d2fe85f6738231127519e72985f93c0c5a3be914e7b14ecef25"
MACRO = "IRONMULE_OFFLINE_MOE_ORDER"
STOCK = "stock"
ADJACENT = "adjacent"
ARMS = (STOCK, ADJACENT)
SEAM = "fastdiv(col_low + tile_width.z - 1, tile_width)"
TAIL = "fastdiv(n_tokens*n_expert_used + tile_width.z - 1, tile_width) + expert"
LAUNCH = """        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, stream);"""

# This predicate is an eligibility check on runtime arguments. It cannot
# identify a tenant, model revision, a qualified local GPU or a safe time.
MATCH = """cc == 860 && ggml_cuda_info().devices[id].nsm == 84 &&
            ggml_cuda_info().devices[id].warp_size == 32 && !use_native_fp4 &&
            gate && fusion_device.gate && fusion_device.glu_op == GGML_GLU_OP_SWIGLU &&
            src0->type == GGML_TYPE_Q4_K && prec_src1 == GGML_PREC_Q8 &&
            ne00 == 2048 && ne01 == 512 && ne02 == 256 && ne03 == 1 &&
            ne10 == 2048 && ne11 == 1 && ne13 == 1 && ne0 == 512 && ne1 == 8 &&
            ne2 == ne12 && ne3 == 1 && n_expert_used == 8 && dedup_bcast &&
            s01 == 8 && s02 == 4096 && s1 == 512 && si1 == 8 && sis1 == 1 &&
            ((J_best == 8 && ne12 >= 2 && ne12 <= 256) ||
             (J_best == 16 && ne12 > 256 && ne12 <= 512))"""


def _once(text, key, replacement):
    need(text.count(key) == 1, "CUDA source anchor")
    return text.replace(key, replacement)


def index_program(parent, arm):
    """Emit the identical descriptors in a new bijective assignment.

    Expert e owns ceil(end/J)-ceil(start/J) seam tiles, and exactly one
    tail (possibly empty). There are e preceding tails. The first free
    index after this expert is e+1+ceil(end/J), exactly the next start.
    """
    need(type(parent) is bytes and sha(parent) == scalar.MAPPER and arm in ARMS, "descriptor source")
    source = parent.decode()
    if arm == ADJACENT:
        # Keep distinct encodings on the left so each substitution has a
        # unique anchor even though the arithmetic becomes the same.
        source = _once(source, f"tile_spec[{SEAM}]", f"tile_spec[expert + {SEAM}]")
        source = _once(source, f"tile_spec[{TAIL}]", f"tile_spec[expert + {SEAM}]")
        need(source.count(f"tile_spec[expert + {SEAM}]") == 2, "missing writer")
    return source


def loop(parent, arm):
    text = index_program(parent, arm)
    lower = text.index("    int col_low  = nex_prev;")
    return text[lower:text.index("\n}", lower)]


def generate(parent, host, arm):
    """Add an internal 8-expert specialization. All other launches stay stock."""
    need(type(host) is bytes and sha(host) == HOST, "MMQ dispatch")
    source = index_program(parent, arm)
    a = source.index("// To reduce shared memory")
    b = source.index("\nvoid ggml_cuda_launch_mm_ids_helper(")
    private = source[a:b]
    need(private.count("static void launch_mm_ids_helper(") == 1 and
         private.count("__global__ void mm_ids_helper(") == 1, "specialization boundary")
    header = '#include "mmid.cuh"'
    unit = _once(host.decode(), header, header + f"""
#ifndef {MACRO}
#error "Experimental MoE order. Offline build only."
#endif
namespace im_order {{
{private}
}} // namespace im_order
""")
    alt = LAUNCH.replace("ggml_cuda_launch_mm_ids_helper(", "im_order::launch_mm_ids_helper<8>(")
    dispatch = f"""        if ({MATCH}) {{
    {alt}
        }} else {{
    {LAUNCH}
        }}"""
    return _once(unit, LAUNCH, dispatch).encode()


def sources(tree):
    files = layout_lab._headers(tree)
    for name, digest in ((PRODUCER, scalar.MAPPER), (DISPATCH, HOST)):
        path = tree / "ggml" / name
        need(path.is_file() and not path.is_symlink() and path.stat().st_size <= 256 * 1024, "CUDA unit")
        files[name] = path.read_bytes()
        need(sha(files[name]) == digest, "CUDA source identity")
    return files
