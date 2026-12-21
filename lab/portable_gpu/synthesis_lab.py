"""Generate and independently test width-adaptive CUDA from a complete Dream study."""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from ironmule import experience, reduce_codegen
from ironmule import reduction_synthesis as synth
from ironmule._experience_store import encode, sha

from . import cuda_dream, reduce_oracle, verify_generations

ORDERS = (("A", "B", "AA"), ("B", "A", "AA"))
REPEATS = 41
LENGTHS = (1, 31, 128, 4099, synth.VOCAB, synth.VOCAB + 1)
_HEADER = b"""#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#define CUDA_CHECK(call) do { if ((call) != cudaSuccess) std::abort(); } while(0)
"""


def _unit(body):
    # The next width can need more workspace than the last launch. The
    # mutable per-launch partition count is never an allocation bound.
    test = reduce_oracle._TEST
    old = "size_t(rows)*im_parts*sizeof(im_key)"
    if test.count(old) != 1 or max(reduce_codegen.PARTS) != 128:
        raise ValueError("unexpected oracle scratch contract")
    test = test.replace(old, "size_t(rows)*128*sizeof(im_key)")
    test = test.replace("rows > 32", "rows > 16")
    return _HEADER + body + test.encode()


def propose(study):
    """Replay the journal first. Only the active parent's reduction is the control."""
    proof = verify_generations.verify(study)
    active = proof["reported_winner"]
    if not active:
        raise ValueError("requires a qualified local reference")
    folders = sorted((p for p in study.iterdir() if p.name.isdigit() and p.is_dir()), key=lambda p: int(p.name))
    controls = [row for row in proof["trials"] if row["event"] == active and row["status"] == "passed"]
    if len(controls) != 1:
        raise ValueError("ambiguous reduction control")
    shape = controls[0]["shape"]
    grids = [json.loads((d / "calibration.json").read_bytes())["timings"] for d in folders[-64:]]
    program = synth.plan(grids)
    stock = reduce_codegen.generate([shape], default=shape)
    stock = stock[:stock.index(b'bool ironmule_reduce_cuda(')].rsplit(b'extern "C"', 1)[0]
    sources = {"control": _unit(stock), "candidate": _unit(synth.source(program))}
    info = {"protocol": "synthesis-lab.v1", "parent": active, "shape": shape,
            "grid_digests": [sha(encode(g)) for g in grids], "program": program,
            "training_rows": sum(map(len, grids)), "kind": "microbenchmark",
            "source": {k: sha(v) for k, v in sources.items()}}
    return info, sources


def _measure(library, values, repeats=0):
    fn = library.ironmule_reduce_measure
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                   ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    fn.restype = ctypes.c_int
    outputs = np.full(len(values), -7, dtype=np.int32)
    samples = (ctypes.c_double * repeats)()
    result = fn(values.ctypes.data, *values.shape, outputs.ctypes.data, repeats, samples)
    if np.isfinite(values).all():
        if result != 1 or not np.array_equal(outputs, values.argmax(axis=1)):
            raise ValueError("synthesized reduction differs from exact greedy reference")
    elif result != 0 or np.any(outputs != -1):
        raise ValueError("nonfinite data must reject the entire batch")
    if any(not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError("invalid device measurements")
    return list(samples)


def _qualify(library):
    rng = np.random.default_rng(20261219)
    matched = rejected = 0
    for width in range(1, 17):
        for length in LENGTHS:
            x = rng.standard_normal((width, length), dtype=np.float32)
            x[0] = -np.abs(x[0])
            x[0, 0] = -0.
            x[0, -1] = 0.
            if width > 1:
                x[1, 0] = x[1, -1] = np.finfo(np.float32).max
            if width > 2:
                x[2] = -np.finfo(np.float32).max
            if width > 3:
                x[3] = 0.
                x[3, -1] = np.nextafter(np.float32(0.), np.float32(1.))
            _measure(library, x)
            matched += width
            for index, value in enumerate((np.nan, np.inf, -np.inf)):
                at = (index % width, (0, length // 2, length - 1)[index])
                original = x[at]
                x[at] = value
                _measure(library, x)
                x[at] = original
                rejected += 1
    return {"matched": matched, "rejected_batches": rejected}


def _evaluate(libraries):
    oracle = {k: _qualify(v) for k, v in libraries.items()}
    periods = []
    for index, order in enumerate(ORDERS):
        rng = np.random.default_rng(71203 + index)
        scores = []
        for width in synth.WIDTHS:
            x = rng.standard_normal((width, synth.VOCAB), dtype=np.float32)
            arms = []
            for name in order:
                lib = libraries["candidate" if name == "B" else "control"]
                samples = _measure(lib, x, REPEATS)
                arms.append({"name": name, "microseconds": samples})
            scores.append({"rows": width, "arms": arms})
        periods.append(scores)
    return {"oracle": oracle, "periods": periods}


def summarize(data):
    """Keep these kernel timings separate from application latency and throughput."""
    wanted = {"matched": sum(range(1, 17)) * len(LENGTHS), "rejected_batches": 16 * len(LENGTHS) * 3}
    if encode(data["oracle"]) != encode({"control": wanted, "candidate": wanted}):
        raise ValueError("incomplete CUDA correctness evidence")
    summary = []
    for order, period in zip(ORDERS, data["periods"], strict=True):
        comparisons = []
        for width, row in zip(synth.WIDTHS, period, strict=True):
            if type(row["rows"]) is not int or row["rows"] != width:
                raise ValueError("unmatched widths")
            medians = {}
            for name, arm in zip(order, row["arms"], strict=True):
                samples = arm["microseconds"]
                if (arm["name"] != name or type(samples) is not list or len(samples) != REPEATS
                        or any(type(t) not in (int, float) or not 0 < t < 1e9 for t in samples)):
                    raise ValueError("invalid controls or timings")
                medians[name] = statistics.median(samples)
            ref = min(medians["A"], medians["AA"])
            comparisons.append({"rows": width, "median_us": medians, "relative_gain": 1 - medians["B"] / ref})
        summary.append(comparisons)
    return {"comparisons": summary, "serving_authorized": False}


def _experiment(root, sources):
    hardware = cuda_dream._hardware()
    if hardware["cc"] != "8.6":
        raise ValueError("this isolated experiment targets SM86")
    libraries = {}
    manifest = {}
    for name in ("control", "candidate"):
        generated = root / (name + ".cu")
        generated.write_bytes(sources[name])
        target = root / (name + ".so")
        subprocess.run(["nvcc", "-std=c++17", "-arch=sm_86", "-O3", "--shared", "-Xcompiler", "-fPIC",
                        str(generated), "-o", str(target)], check=True, cwd=root, timeout=120)
        manifest[name] = sha(target.read_bytes())
        libraries[name] = ctypes.CDLL(str(target))
    return {"hardware": hardware, "binary": manifest, **_evaluate(libraries)}


def run(study, destination):
    info, sources = propose(study)
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, code in sources.items():
        (destination / f"{name}.cu").write_bytes(code)
    # A separate Python process regenerates both units from the verified study.
    # No user-provided library path or prewritten CUDA source is accepted.
    command = [sys.executable, "-m", "lab.portable_gpu.synthesis_lab", str(study), "--child"]
    env = {k: v for k, v in os.environ.items() if k in
           ("PATH", "HOME", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory() as work:
        result = subprocess.run(command, cwd=work, env=env, timeout=360, check=True, stdout=subprocess.PIPE)
    payload = json.loads(result.stdout)
    if payload["proposal"] != info:
        raise ValueError("compiled a different program")
    report = {**payload, "summary": summarize(payload["measurements"])}
    (destination / "report.json").write_bytes(encode(report))
    memory = experience.Memory(destination / "experience")
    memory.append("cuda.synthesis.measurement", {"parent": info["parent"], "hardware": report["measurements"]["hardware"]},
                  report, artifacts={f"{k}.cu": v for k, v in sources.items()})
    memory.export(destination / "experience.zip")
    return replay(study, destination)


def replay(study, root):
    info, sources = propose(study)
    report = json.loads((root / "report.json").read_bytes())
    with tempfile.TemporaryDirectory() as work:
        db = experience.Memory(Path(work) / "copy")
        if db.import_file(root / "experience.zip") != 1 or db.verify()["entries"] != 1:
            raise ValueError("invalid synthesis journal")
        record, = db.entries(kind="cuda.synthesis.measurement")
        expected = {"parent": info["parent"], "hardware": report["measurements"]["hardware"]}
        if (encode(record["payload"]) != encode(report) or encode(record["scope"]) != encode(expected)
                or encode(report["proposal"]) != encode(info)
                or encode(report["summary"]) != encode(summarize(report["measurements"]))):
            raise ValueError("altered synthesis evidence")
        for key, source in sources.items():
            name = key + ".cu"
            if db.read_artifact(record["id"], name) != source or (root / name).read_bytes() != source:
                raise ValueError("altered synthesized CUDA")
    return report["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        info, sources = propose(args.study)
        with tempfile.TemporaryDirectory() as work:
            result = {"proposal": info, "measurements": _experiment(Path(work), sources)}
    elif args.replay:
        result = replay(args.study, args.replay)
    else:
        result = run(args.study.resolve(), args.out)
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
