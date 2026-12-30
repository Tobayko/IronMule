"""Measure both workers around the native operators of a whole CPU wave."""

import ctypes as C
import resource
import sys
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_inner105_trial as trial
from . import dream_pack106 as previous
from . import dream_pack106_worker as inputs
from .dream_match import need

base = trial.base
CASES = ((10661, 55, 10), (10667, 55, 7), (10669, 59, 2))
EXTRA = {7: {8: 33, 9: 47}, 2: {2: 29, 13: 59, 15: 59}}
CAPACITY = 32768
HEADER = r"""
struct im_phase {
    const char *op, *dtype;
    int64_t start, finish, cpu;
};
struct im_thread {
    struct im_phase slot[32768];
    int length;
};
static struct im_thread im_data[2];
static int im_recording;
static int64_t im_stamp(clockid_t id) {
    struct timespec t;
    if (clock_gettime(id,&t)) abort();
    return (int64_t)t.tv_sec*1000000000+t.tv_nsec;
}
void im_enable(void) {
    im_data[0].length=im_data[1].length=0;
    im_recording=1;
}
void im_disable(void) { im_recording=0; }
int im_index(int i) { return im_data[i].length; }
struct im_phase *im_read(int i) { return im_data[i].slot; }
"""
START = r"""
        const int enabled = im_recording;
        int64_t started=0,proc=0;
        if (enabled) {
            if (state->ith<0 || state->ith>=2 || params.nth!=2) abort();
            started=im_stamp(CLOCK_MONOTONIC);
            proc=im_stamp(CLOCK_THREAD_CPUTIME_ID);
        }
"""
STOP = r"""
        if (enabled) {
            const int64_t cpu=im_stamp(CLOCK_THREAD_CPUTIME_ID)-proc;
            const int64_t end=im_stamp(CLOCK_MONOTONIC);
            struct im_thread *worker=im_data+state->ith;
            if (worker->length>=32768) abort();
            const struct ggml_tensor *a=node->src[0];
            worker->slot[worker->length++]=(struct im_phase){
                ggml_op_name(node->op),a ? ggml_type_name(a->type):"none",
                started,end,cpu
            };
        }
"""


def source(raw):
    need(sha(raw) == base.build.CPU, "unverified native CPU source")
    text = raw.decode()
    for anchor, before in (
        ("static thread_ret_t ggml_graph_compute_thread(void * data) {", HEADER),
        (
            "        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);",
            START,
        ),
        ("        if (state->ith == 0 && cplan->abort_callback &&", STOP),
    ):
        text = base.build.inject(text, anchor, before + anchor)
    return text.encode()


class Event(C.Structure):
    _fields_ = [("op", C.c_char_p), ("dtype", C.c_char_p)] + [
        (name, C.c_int64) for name in ("start", "finish", "cpu")
    ]


def controller():
    lib = C.CDLL("/libexec/libggml-cpu.so.1")
    for name, args, restype in (
        ("im_read", [C.c_int], C.POINTER(Event)),
        ("im_index", [C.c_int], C.c_int),
        ("im_enable", [], None),
        ("im_disable", [], None),
    ):
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = restype
    return lib


def summarize(buffers, lo, hi, start, end):
    """Count each native node envelope once, inclusive of internal synchronization."""
    need(0 <= lo < hi <= CAPACITY, "missing node range")
    last = start
    bins = {}
    for i in range(lo, hi):
        a, b = [buf[i] for buf in buffers]
        need(a.op == b.op and a.dtype == b.dtype, "unpaired nodes")
        left, right = min(a.start, b.start), max(a.finish, b.finish)
        need(
            last <= left < right <= end
            and a.finish > a.start
            and b.finish > b.start
            and min(a.cpu, b.cpu) >= 0,
            "overlapping or incomplete node intervals",
        )
        last = right
        key = a.op.decode() + "/" + a.dtype.decode()
        v = bins.setdefault(key, [0] * 9)
        overlap = max(0, min(a.finish, b.finish) - max(a.start, b.start))
        for j, x in enumerate(
            (
                1,
                right - left,
                overlap,
                abs(a.finish - b.finish),
                abs(a.start - b.start),
                a.finish - a.start,
                b.finish - b.start,
                a.cpu,
                b.cpu,
            )
        ):
            v[j] += x
    return bins


def wave(e, jobs, case, lib):
    original = e._decode_batch
    marks = []

    def invoke(b, outputs, **kwargs):
        start = base.clock()
        result = original(b, outputs, **kwargs)
        stop = base.clock()
        last = 0
        if lib:
            last = lib.im_index(0)
            need(lib.im_index(1) == last, "different node counts")
        marks.append(
            (
                start,
                stop,
                last,
                b.n_tokens,
                b.pos[0] == 0,
                [int(b.seq_id[i][0]) for i in outputs],
            )
        )
        return result

    if lib:
        lib.im_enable()
    with patch.object(e, "_decode_batch", invoke):
        row = trial.wave(e, jobs, case, "stock", None, False)
    buffers = []
    if lib:
        lib.im_disable()
        buffers = [lib.im_read(i) for i in range(2)]
    last = 0
    calls = []
    for start, stop, hi, n, prefill, slots in marks:
        groups = summarize(buffers, last, hi, start, stop) if lib else {}
        calls.append([n, prefill, slots, stop - start, groups])
        last = hi
    need(len(calls) == 24, "incomplete wave")
    return {**row, "calls": calls}


def run(binary, marked):
    model, identity = base.setup(binary)
    lib = controller() if marked else None
    records = []
    with (
        base.closing(base.trace.GgufTokenizer(str(model))) as tok,
        base.engine(model) as e,
        patch.object(previous, "EXTRA", EXTRA),
    ):
        e.prefill_batch = True
        for case in CASES:
            jobs = inputs.inputs(tok, case)
            records.append(
                {**wave(e, jobs, case, lib), "prompts": base.prior.panel.receipt(jobs)}
            )
    with patch.object(base.trace, "LIBS", identity["native"]):
        base.trace.loaded(base.trace.gg.bindings())
    return {
        "identity": identity,
        "records": records,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    need(sys.argv[2] in ("stock", "trace"), "stage")
    print(encode(run(sys.argv[1], sys.argv[2] == "trace")).decode())
