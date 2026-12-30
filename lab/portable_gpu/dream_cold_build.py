"""Generate one direct CPU implementation from a uniquely surviving local experiment."""

import argparse
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_delta_ablation as previous
from . import dream_delta_tiles as tiles

plan, need = previous.plan, previous.need
PARENT = "836966c57492d0ab0a72c1682ec5172c6ad4e3debffacf6551e1a7cbdcbe73bf"


def select(db):
    db.verify()
    r = plan.record(db, "ablation")
    need(r and sha(encode(r["payload"])) == PARENT, "missing local ablation")
    result = r["payload"]
    need(
        result["next"] == "require_new_cold_validation"
        and result["shadow_only"]
        and not any(result[k] for k in plan.DENY),
        "invalid selection",
    )
    raw = previous.read("shadow")
    need(encode(previous.evaluate(raw)) == encode(result), "changed ablation")
    (tile,) = result["survivors"]
    need(
        int(tile) in tiles.TILES and result["effects"][tile]["wins"] == 24,
        "ambiguous selection",
    )
    return r["id"], int(tile)


# A private process owns one synchronous graph. Keep counters per lane to
# avoid introducing a synchronization point inside the measured recurrence.
GUARD = r"""
struct alignas(64) im_lane {
    int index;
    int64_t rows[216][5];
};
static im_lane im_evidence[2];
static bool im_collect=false;
extern "C" void im_cold_reset() {
    GGML_ASSERT(!im_collect);
    memset(im_evidence,0,sizeof(im_evidence));
    im_collect=true;
}
extern "C" int im_cold_read(int64_t * data) {
    GGML_ASSERT(im_collect);
    im_collect=false;
    const int count=im_evidence[0].index;
    if (count!=im_evidence[1].index) return -1;
    for (int i=0;i<2;++i) {
        memcpy(data+216*5*i,im_evidence[i].rows,sizeof(im_evidence[i].rows));
    }
    return count;
}
static bool im_supported(const ggml_tensor * dst) {
    const ggml_tensor * v=dst->src[2];
    const int64_t w=v->ne[2], n=v->ne[3];
    if (v->ne[0]!=128 || v->ne[1]!=16 || (w!=26 && w!=55) || (n!=1 && n!=2)
        || ggml_get_op_params_i32(dst,0)!=1 || dst->type!=GGML_TYPE_F32
        || !ggml_is_contiguous(dst) || dst->ne[0]!=2048 || dst->ne[1]!=(w+128)*n
        || dst->ne[2]!=1 || dst->ne[3]!=1) return false;
    for (int i=0;i<6;++i) {
        const ggml_tensor * a=dst->src[i];
        if (a->type!=GGML_TYPE_F32) return false;
        if (i<3) {
            if (!ggml_is_contiguous_rows(a) || a->ne[0]!=128 || a->ne[1]<1 ||
                16%a->ne[1] || a->ne[2]!=w || a->ne[3]!=n) return false;
        } else {
            if (!ggml_is_contiguous(a) || a->ne[3]!=n) return false;
            if (i<5 && (a->ne[0]!=1 || a->ne[1]!=16 || a->ne[2]!=w)) return false;
            if (i==5 && (a->ne[0]!=128 || a->ne[1]!=128 || a->ne[2]!=16)) return false;
        }
    }
    return true;
}
"""
SETUP = r"""
    const bool direct=nth==2 && !disable_chunking && nchunk==8 && im_supported(dst);
    int64_t * record=nullptr;
    if (im_collect && nth==2) {
        im_lane & lane=im_evidence[ith];
        GGML_ASSERT(lane.index<216);
        record=lane.rows[lane.index++];
        record[0]=V->ne[2];
        record[1]=V->ne[3];
    }
"""
DISPATCH = r"""
        if (direct) {
            im_rows<SELECTED>(params,dst,ir0,ir1);
            if (record) record[2]|=1LL<<current_chunk;
        } else {
            ggml_compute_forward_gated_delta_net_one_chunk(params, dst, ir0, ir1);
            if (record) record[3]|=1LL<<current_chunk;
        }
        if (record) ++record[4];
"""


def source(raw, tile):
    need(
        type(tile) is int and tile in tiles.TILES and sha(raw) == tiles.probe.PIN,
        "changed source or tile",
    )
    # Use the exact same generated template as the byte comparison. Strip
    # the complete shadow harness and retain the original graph scheduling.
    template = (
        tiles.source(raw)
        .decode()
        .split("template<int tile>\nstatic void im_rows(", 1)[1]
    )
    helper = (
        "template<int tile>\nstatic void im_rows("
        + template.split("#include <time.h>", 1)[0]
    )
    need("im_compare" not in helper and helper.count(tiles.BODY) == 1, "shadow residue")
    prefix, tail = raw.decode().split(tiles.probe.ANCHOR)
    body, end = tail.split("\n}\n\nvoid ggml_compute_forward_gated_delta_net(")
    ptr = "    int current_chunk = ith;"
    inject = tiles.probe.build.inject
    body = inject(body, ptr, ptr + SETUP)
    body = inject(
        body,
        "        ggml_compute_forward_gated_delta_net_one_chunk(params, dst, ir0, ir1);",
        inject(DISPATCH, "SELECTED", str(tile)),
    )
    return (
        prefix
        + helper
        + GUARD
        + tiles.probe.ANCHOR
        + body
        + "\n}\n\nvoid ggml_compute_forward_gated_delta_net("
        + end
    ).encode()


def compile_direct(store, native, stock, folder):
    _, tile = select(Memory(store / "experience"))
    raw = (native / "ggml/src/ggml-cpu/ops.cpp").read_bytes()
    receipt = tiles.probe.build._compile(
        native, stock, folder, "ops.cpp", source(raw, tile)
    )
    return {"tile": tile, "parent": PARENT, **receipt}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("store", "native", "stock", "folder"):
        cli.add_argument(name, type=Path)
    print(encode(compile_direct(**vars(cli.parse_args()))).decode())
