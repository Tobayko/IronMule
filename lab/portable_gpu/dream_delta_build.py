"""Instrument the two CPU workers inside one Gated Delta Net operation."""

import argparse
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_native_cpu as build

PIN = "65c6a8fa31ae2120808f794e7d1aa9dac8f9b42d40a7fcefde7bfb5fd340bdc0"
UNIT = "ops.cpp"
ANCHOR = "static void ggml_compute_forward_gated_delta_net_f32("
# Only enable between synchronous calls in a dedicated two-thread worker.
# No extra barriers. Each thread writes its own lane.
TOOLS = r"""
#include <time.h>
struct alignas(64) im_lane {
    int64_t cursor;
    int64_t row[18][14];
};
static im_lane im_lanes[2];
static bool im_record=false;
static int64_t im_time(clockid_t type) {
    struct timespec t;
    GGML_ASSERT(clock_gettime(type,&t)==0);
    return int64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
extern "C" void im_delta_begin() {
    GGML_ASSERT(!im_record);
    im_lanes[0].cursor=im_lanes[1].cursor=0;
    im_record=true;
}
extern "C" int64_t im_delta_end(int64_t * dst) {
    GGML_ASSERT(im_record);
    im_record=false;
    for (int id=0;id<2;++id) {
        if (im_lanes[id].cursor!=18) return -1;
        memcpy(dst+id*18*14, im_lanes[id].row,sizeof(im_lanes[id].row));
    }
    return 18;
}
"""
SETUP = r"""
    const int64_t im_start=im_record ? im_time(CLOCK_MONOTONIC) : 0;
    int64_t im_chunks=0;
    uint64_t im_mask=0;
    if (im_record) GGML_ASSERT(nth==2 && ith>=0 && ith<2 && nr>0 && nr<=32);
"""
AFTER = r"""
    const int64_t im_ready=im_record ? im_time(CLOCK_MONOTONIC) : 0;
    const int64_t im_cpu=im_record ? im_time(CLOCK_THREAD_CPUTIME_ID) : 0;
"""
COUNT = r"""
        if (im_record) {
            GGML_ASSERT(ir0>=0 && ir1>ir0 && ir1<=32);
            const uint64_t bits=((uint64_t(1)<<(ir1-ir0))-1)<<ir0;
            GGML_ASSERT((bits&im_mask)==0);
            im_mask|=bits;
            ++im_chunks;
        }
"""
FINISH = r"""
    if (im_record) {
        const int64_t cpu=im_time(CLOCK_THREAD_CPUTIME_ID)-im_cpu;
        const int64_t end=im_time(CLOCK_MONOTONIC);
        im_lane & lane=im_lanes[ith];
        GGML_ASSERT(lane.cursor<18);
        const int64_t rec[14]={ith,lane.cursor,V->ne[0],V->ne[1],V->ne[2],V->ne[3],
            dst->src[3]->ne[0],ggml_get_op_params_i32(dst,0),im_start,im_ready,end,cpu,
            int64_t(im_mask),im_chunks};
        memcpy(lane.row[lane.cursor++],rec,sizeof(rec));
    }
"""


def source(data):
    build.need(sha(data) == PIN, "ops input")
    start, body = data.decode().split(ANCHOR)
    body, tail = body.split("\n}\n\nvoid ggml_compute_forward_gated_delta_net(")
    body = ANCHOR + body
    for anchor, extra in (
        ("    int ith = params->ith;", SETUP),
        ("    ggml_barrier(params->threadpool);", AFTER),
        (
            "        ggml_compute_forward_gated_delta_net_one_chunk(params, dst, ir0, ir1);",
            COUNT,
        ),
    ):
        body = build.inject(body, anchor, anchor + extra)
    return (
        start
        + TOOLS
        + body
        + FINISH
        + "\n}\n\nvoid ggml_compute_forward_gated_delta_net("
        + tail
    ).encode()


def compile_probe(native, stock, output):
    data = (native / "ggml/src/ggml-cpu" / UNIT).read_bytes()
    return build._compile(native, stock, output, UNIT, source(data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "stock", "output"):
        cli.add_argument(name, type=Path)
    print(encode(compile_probe(**vars(cli.parse_args()))).decode())
