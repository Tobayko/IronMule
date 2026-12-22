"""Private, untimed expert routing capture for the pinned 35B direct workloads.

The only captured tensors are the integer tile map and the unpadded destination
permutation. Neither a device trace nor its replay authorizes a serving change.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import io
import json
import os
import zipfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from ironmule import moe_codegen
from ironmule._experience_store import DIGEST, encode, sha

from . import kernel_profile, paired_35b, paired_watch

VERSION = "ggml-q4k-route-v1"
REFERENCE = "508493c34ae724abeb8263e15476b1e753e124d7b4a09bb5747c97feb6f409f5"
PROFILE = "b5e8fa52f0e04d220d8cf865bebefadde38bbaa5d6b24286dc9781ad9ebab8ff"
LAYERS = 39
TOP_K = 8
EXPERTS = 256
_LIMIT = 48 << 20
_PINS = {
    "mmq.cu": moe_codegen.PINS["mmq.cu"],
    "mmid.cu": "11021543682099fdc7e4dfc1b22c00bb6192ddf386f5613ef30af0a9db796f3b",
    "mmid.cuh": "5e0900519e6e8b8c8636b8199daff03b0197bf7a9d06d45276d5cf77477397a7",
    "mmq.cuh": "eb43a3d506bc6a90cd33357c27b493ef704308fe082c4948ed940ca7f8c29c89",
    "graph.cuh": "e7bb53de23581749c9aacf08ad56cf6682e8d462e6101e14775a1cec753688bd",
}

# The capture is off during initialization, full decode and all other callers.
# A mismatch invalidates the batch. The output buffer never contains allocator
# padding or inactive memory. Its largest supported prompt is the 298-row pair.
_DECL = b"""
#include <mutex>
#include <cstring>

namespace {
std::mutex im_routes_lock;
int im_rows = 0, im_width = 0, im_layers = 0;
constexpr int im_capacity = 39 * ((256 + 298) * 4 + 8 * 298);
int32_t im_routes[im_capacity];
}

extern "C" __attribute__((visibility("default"))) int ironmule_routes_begin(int rows, int width) {
    std::lock_guard<std::mutex> guard(im_routes_lock);
    if (im_rows || rows < 1 || rows > 298 || (width != 8 && width != 16)) return 0;
    im_rows = rows;
    im_width = width;
    im_layers = 0;
    return 1;
}

extern "C" __attribute__((visibility("default"))) int ironmule_routes_end(void *out, int words) {
    std::lock_guard<std::mutex> guard(im_routes_lock);
    if (!im_rows) return 0;
    const int slots = 8 * im_rows;
    const int tiles = 256 + (slots + im_width - 1) / im_width;
    const bool ok = out && im_layers == 39 && words == 39 * (tiles * 4 + slots) && words <= im_capacity;
    if (ok) std::memcpy(out, im_routes, words * sizeof(int32_t));
    im_rows = 0;
    return ok ? 1 : 0;
}
"""

_HOOK = b"""
        if (src0->type == GGML_TYPE_Q4_K && fusion && fusion->gate) {
            std::lock_guard<std::mutex> guard(im_routes_lock);
            if (im_rows) {
                cudaStreamCaptureStatus status;
                CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
                if (status != cudaStreamCaptureStatusNone || im_layers < 0 || im_layers >= 39 ||
                    fallback || prec_src1 != GGML_PREC_Q8 || J_best != im_width ||
                    ne12 != im_rows || n_expert_used != 8 || ne02 != 256 ||
                    ntj != 256 + (8 * im_rows + im_width - 1) / im_width) {
                    im_layers = -1;
                } else {
                    int32_t *target = im_routes + im_layers * (4 * ntj + 8 * im_rows);
                    CUDA_CHECK(cudaMemcpyAsync(target, tile_spec.get(), ntj * sizeof(ggml_cuda_mm_id_tile_spec),
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(target + 4 * ntj, ids_dst.get(), 8 * im_rows * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    ++im_layers;
                }
            }
        }
"""


def _require(ok, message):
    if not ok:
        raise ValueError(f"unverified expert routes ({message})")


def instrument(tree: Path):
    """Instrument one disposable, freshly unpacked llama.cpp tree before its first build."""
    root = Path(tree) / moe_codegen.TARGET
    _require(root.resolve(strict=True) == root.absolute(), "symlink in source path")
    for name, digest in _PINS.items():
        path = root / name
        info = path.lstat()
        _require(path.is_file() and not path.is_symlink() and info.st_nlink == 1
                 and info.st_uid == os.geteuid() and not info.st_mode & 0o022 and info.st_size <= 1 << 20
                 and sha(path.read_bytes()) == digest, "pinned source")
    path = root / "mmq.cu"
    stock = path.read_bytes()
    anchor = b"/*write_inverse =*/ dedup_bcast, stream);\n        CUDA_CHECK(cudaGetLastError());"
    include = b"#include <cstdint>\n"
    _require(sha(stock) == _PINS[path.name] and stock.count(include) == stock.count(anchor) == 1, "MMQ anchor")
    body = stock.replace(include, include + _DECL).replace(anchor, anchor + _HOOK)
    moe_codegen._write(path, body)
    return sha(body)


def _words(n, width):
    _require(type(n) is int and 1 <= n <= 298 and type(width) is int and width in (8, 16), "input size")
    return (EXPERTS + (TOP_K*n + width - 1)//width)*4 + TOP_K*n


def _reference(raw):
    _require(sha(raw) == REFERENCE, "reference digest")
    ref = json.loads(raw)
    _require(ref["profile"] == PROFILE and ref["model"] == paired_watch.MODEL_SHA256
             and ref["workload"] == [paired_35b.workload_digest(s) for s in paired_35b.SEEDS], "reference inputs")
    return ref


def _validate(tables, ids, n, width):
    """Regenerate every seam and tail from the expert endpoints and verify the scatter."""
    slots = TOP_K*n
    columns = (_words(n, width)-slots)//4
    seams = columns - EXPERTS
    _require(tables.dtype == ids.dtype == np.dtype("<i4") and tables.shape == (LAYERS, columns, 4)
             and ids.shape == (LAYERS, slots), "record shape")
    _require(np.all(np.sort(ids, axis=1) == np.arange(slots)), "destination permutation")
    tails = tables[:, seams:]
    _require(np.all(tails[:, :, 0] == np.arange(EXPERTS)) and np.all(tables[:, :, 3] == 0),
             "expert identity or padding")
    ends = tails[:, :, 2].astype(np.int64)
    counts = np.diff(ends, axis=1, prepend=0)
    _require(np.all(ends[:, -1] == slots) and counts.min() >= 0 and counts.max() <= n, "expert counts")
    for layer, (table, dest) in enumerate(zip(tables, ids, strict=True)):
        start = 0
        expected = [None] * columns
        for expert, end in enumerate(ends[layer].tolist()):
            while min(start + width, end) > (seam := (start + width - 1)//width)*width:
                high = min(start + width, end)
                expected[seam] = [expert, start, high, 0]
                start = high
            expected[seams + expert] = [expert, start, end, 0]
            start = end
        _require(table.tolist() == expected, "noncontiguous tile or incorrect seam")
        # A given token cannot pick the same expert twice. The pinned helper
        # visits token positions in ascending order inside every expert.
        ordered = np.diff(dest//TOP_K) > 0
        edges = ends[layer, :-1]
        ordered[edges[(edges > 0) & (edges < slots)]-1] = True
        _require(ordered.all(), "duplicate or unordered tokens within expert")


def _batch(raw, n, width):
    words = _words(n, width)
    size = LAYERS*words*4
    _require(len(raw) == size, "native record length")
    cells = np.frombuffer(raw, dtype="<i4").reshape(LAYERS, words)
    tables = cells[:, :-TOP_K*n].reshape(LAYERS, -1, 4)
    ids = cells[:, -TOP_K*n:]
    _validate(tables, ids, n, width)
    return tables, ids


def _check_scope(scope, ref):
    hw, binary = scope["hardware"], scope["binary"]
    _require(scope["version"] == VERSION and scope["model"] == ref["model"]
             and scope["workload"] == ref["workload"] and scope["reference"] == REFERENCE
             and scope["source"] == sha(Path(__file__).read_bytes())
             and scope["graphs_disabled"] is True and scope["serving_authorized"] is False
             and scope["performance_evidence"] is False
             and encode(scope["oracle"]) == encode({"matched": 40, "fallback_batches": 3}), "scope")
    _require(hw["gpu"] == "NVIDIA RTX A6000" and hw["cc"] == "8.6" and type(hw["vram_mib"]) is int
             and hw["vram_mib"] >= 44000 and DIGEST.fullmatch(hw["device_sha256"])
             and all(type(hw[f]) is str and hw[f] for f in ("cpu", "arch", "driver"))
             and {"backend/CUDA", "llama_backend_init", "ggml_init", "ggml_backend_reg_count"} <= set(binary)
             and all(DIGEST.fullmatch(d) for d in binary.values()), "hardware or binary")


@lru_cache(maxsize=1)
def _replay(raw):
    records = defaultdict(list)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = {f"{s}-{k}.i32" for s in paired_35b.SEEDS for k in kernel_profile.CASES}
        names.update({"scope.json", "reference.json", "observed.json"})
        _require(len(z.infolist()) == len(names) and set(z.namelist()) == names
                 and sum(i.file_size for i in z.infolist()) <= _LIMIT, "archive inventory")
        ref = _reference(z.read("reference.json"))
        scope = json.loads(z.read("scope.json"), object_pairs_hook=paired_watch._unique_pairs)
        _check_scope(scope, ref)
        _require(z.read("observed.json") == encode(ref["waves"]), "answers, prompts or native shapes")
        _require(set(scope["tables_sha256"]) == set(ref["waves"]), "table digests")
        for seed in paired_35b.SEEDS:
            for name in kernel_profile.CASES:
                label = f"{seed}-{name}"
                data = z.read(label + ".i32")
                _require(sha(data) == scope["tables_sha256"][label], "modified routes")
                row = ref["waves"][label]
                width, offset = row["width"], 0
                for batch in row["full_shapes"]:
                    n = batch["prompt"]
                    if not n:
                        continue
                    size = LAYERS*_words(n, width)*4
                    table, ids = _batch(memoryview(data)[offset:offset+size], n, width)
                    records[seed, width, n].append((table, ids))
                    offset += size
                _require(offset == len(data), "unassigned route data")
    return scope, records


def _read(path):
    path = Path(path)
    _require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= _LIMIT, "archive size")
    return _replay(path.read_bytes())


def audit(path):
    """Return only verified workload and capture details. Pin the archive hash separately."""
    scope, records = _read(path)
    return {"hardware": dict(scope["hardware"]), "model": scope["model"], "reference": scope["reference"],
            "records": sum(LAYERS*len(v) for v in records.values()),
            "by_size": {f"{s}-{width}-{n}": LAYERS*len(v) for (s, width, n), v in sorted(records.items())},
            "answers": sum(len(tasks) for s in paired_35b.SEEDS for tasks, _ in kernel_profile.panel(s).values()),
            "serving_authorized": False, "performance_evidence": False}


def _grouped(path, width, seed, index):
    _require(type(width) is int and width in (8, 16) and (
        seed is None or type(seed) is int and seed in paired_35b.SEEDS), "filter")
    _, records = _read(path)
    groups = defaultdict(list)
    for (s, j, n), batches in records.items():
        if j == width and seed in (None, s):
            groups[n].extend(pair[index] for pair in batches)
    return {n: np.concatenate(rows) for n, rows in groups.items()}


def load_tables(path, width=8, *, seed=None):
    """Return prompt row count -> int32 [records, 256+ceil(8*n/width), 4]."""
    return _grouped(path, width, seed, 0)


def load_destinations(path, width=8, *, seed=None):
    """Return matching unpadded int32 [records, 8*n] GPU destination indices."""
    return _grouped(path, width, seed, 1)


def _capture(engine, lib, tokenizer, tasks, split, expected):
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": task.prompt}],
               tokenize=True, add_generation_prompt=True, enable_thinking=False) for task in tasks]
    _require(sha(encode(prompts)) == expected["prompt_sha256"], "tokenized input")
    engine._clear()
    native = engine._decode_batch
    width = expected["width"]
    captures = []

    def wrapped(batch, outputs, **kwargs):
        original = expected["full_shapes"][len(shapes)]
        n = original["prompt"]
        if not n:
            return native(batch, outputs, **kwargs)
        _require(not original["decode"] and n == batch.n_tokens and len(outputs) == original["logits"],
                 "unexpected prompt dimensions")
        count = _words(n, width)*LAYERS
        buf = ctypes.create_string_buffer(4*count)
        _require(lib.ironmule_routes_begin(n, width) == 1, "busy route capture")
        try:
            result = native(batch, outputs, **kwargs)
        finally:
            ok = lib.ironmule_routes_end(buf, count)
        _require(ok == 1, "missing layer, mismatched kernel or stream capture")
        captures.append(buf.raw)
        return result

    engine._decode_batch = wrapped
    try:
        with kernel_profile.observe(engine, lambda: None, lambda _: contextlib.nullcontext(), lambda: None) as (_, shapes):
            answers = kernel_profile._run(engine, tokenizer, tasks, split, prompts)
    finally:
        engine._decode_batch = native
    observed = {"width": width, "lengths": list(map(len, prompts)), "prompt_sha256": sha(encode(prompts)),
                "reference": answers, "full_shapes": shapes}
    _require(encode(observed) == encode(expected) and all(a["correct"] for a in answers), "graded reference replay")
    return observed, b"".join(captures)


def collect(model: Path, output: Path, reference: Path):
    _require(os.getenv("GGML_CUDA_DISABLE_GRAPHS") == "1" and not os.getenv("LD_PRELOAD")
             and not os.getenv("GGML_BACKEND_PATH") and not any(k.startswith("IRONMULE_MOE_") for k in os.environ),
             "graph or backend configuration")
    os.environ.update(IRONMULE_GGML_REDUCTION_TRIAL="1", IRONMULE_GGML_PREFILL_BATCH="1",
                      IRONMULE_ARGMAX="1", IRONMULE_GGML_PACK="0", IRONMULE_KG="0",
                      IRONMULE_W4="0", IRONMULE_PILOT="0")
    from ironmule import ggml_engine as gg
    from ironmule.ggml_binary import loaded_objects
    from ironmule.gguf_tokenizer import GgufTokenizer

    from . import cuda_dream, reduction_build

    raw = reference.read_bytes()
    ref = _reference(raw)
    hw = cuda_dream._hardware()
    _require(hw["gpu"] == "NVIDIA RTX A6000" and hw["cc"] == "8.6" and hw["vram_mib"] >= 44000, "device")
    _require(gg.file_sha256(str(model)) == paired_watch.MODEL_SHA256, "model")
    library = Path(os.environ["LLAMA_CPP_LIB_PATH"]) / "libggml-cuda.so"
    digest = gg.file_sha256(str(library))
    probe = reduction_build.probe(library, (256, 64))
    _require(encode(probe["oracle"]) == encode({"matched": 40, "fallback_batches": 3}), "reduction oracle")
    observed, digests = {}, {}
    with contextlib.closing(GgufTokenizer(str(model))) as tokenizer, contextlib.closing(gg.GgmlEngine(
            str(model), seqs=16, seq_ctx=1024, threads=6, speculate=False, flash_attn=True,
            kv_unified=False, kv_f32=False)) as engine:
        binary = loaded_objects(engine.L.llama_cpp._lib)
        _require(gg.cuda_kernel_device(engine.L) and engine.recurrent and engine.gpu_layers == 999
                 and not engine.prefix_reuse and not engine.pack and engine.prefill_batch
                 and engine._argmax_only is not None and not engine.settings.get("kv_unified")
                 and engine.settings.get("flash_attn") and binary.get("backend/CUDA") == digest, "GGML backend")
        lib = ctypes.CDLL(str(library), mode=os.RTLD_NOLOAD)
        lib.ironmule_routes_begin.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.ironmule_routes_begin.restype = ctypes.c_int
        lib.ironmule_routes_end.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.ironmule_routes_end.restype = ctypes.c_int
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("reference.json", raw)
            for seed in paired_35b.SEEDS:
                for key, (tasks, split) in kernel_profile.panel(seed).items():
                    label = f"{seed}-{key}"
                    row, data = _capture(engine, lib, tokenizer, tasks, split, ref["waves"][label])
                    observed[label] = row
                    digests[label] = sha(data)
                    z.writestr(label + ".i32", data)
                    print("captured", seed, key, len(tasks), flush=True)
            _require(hw == cuda_dream._hardware() and binary == loaded_objects(engine.L.llama_cpp._lib),
                     "runtime changed")
            scope = {"version": VERSION, "hardware": hw, "binary": binary, "model": ref["model"],
                     "workload": ref["workload"], "reference": REFERENCE, "source": sha(Path(__file__).read_bytes()),
                     "oracle": probe["oracle"], "graphs_disabled": True, "serving_authorized": False,
                     "performance_evidence": False, "tables_sha256": digests}
            z.writestr("observed.json", encode(observed))
            z.writestr("scope.json", encode(scope))
    return audit(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("/work/reference.json"))
    args = parser.parse_args()
    result = collect(args.model, args.output, args.reference)
    print("verified routes", result["records"], result["answers"], flush=True)
