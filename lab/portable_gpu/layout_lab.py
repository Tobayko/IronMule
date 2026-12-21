"""Link and test the actual fused Q4_K specialization in a private laboratory."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import tempfile
from pathlib import Path

from ironmule import experience, expert_layout
from ironmule._experience_store import DIGEST, encode, sha

from . import cuda_dream, layout_oracle

HEADERS = "b35eb8803be3b1dd7d3c1871ed14d553e36e6f4ed9dd0a5e3b6a89414efd6bae"
TARGET = "src/ggml-cuda/mmq.cuh"
WORKER = Path(__file__).with_name("mmq_oracle.cu")
FLAGS = ("-std=c++17", "-O3", "-arch=sm_86", "-DGGML_USE_CUDA", "-Iinclude", "-Isrc")
# Match the pinned ggml-cuda release build for all new instrumented experiments.
# In particular, the fused SwiGLU path contains an exponential and division.
SERVICE_FLAGS = (*FLAGS, "-DNDEBUG", "-DGGML_CUDA_USE_GRAPHS", "-use_fast_math", "-extended-lambda", "-Xcompiler=-fPIC")
SERVICE = "mmq-layout.v3"


def _headers(tree):
    # Copy only verified bytes. Never compile from the input tree or a supplied diff.
    base = tree / "ggml"
    files = {}
    size = 0
    for directory in ("include", "src", "src/ggml-cuda", "src/ggml-cuda/vendors"):
        for p in (base / directory).iterdir():
            if p.suffix in (".h", ".hpp", ".cuh"):
                size += p.lstat().st_size
                if p.is_symlink() or not p.is_file() or size > 16*1024*1024 or len(files) >= 128:
                    raise ValueError("invalid MMQ include inventory")
                files[str(p.relative_to(base))] = p.read_bytes()
    if sha(encode({k: sha(v) for k, v in files.items()})) != HEADERS:
        raise ValueError("unrecognized MMQ include inventory")
    return files


_WORKER_SHA256 = "60d948788ad6fbcd1b923c3103f62573cbb6e022a474fba085cd4bbc7ae75990"
_COUNT_ROW = struct.Struct("<5q")


def _instrument(worker):
    """Read the device counter outside event intervals, including across graph capture."""
    if sha(worker) != _WORKER_SHA256:
        raise ValueError("unexpected MMQ worker source")
    edits = (
        (b"static void evaluate(", b"static void evaluate(long long * counts, "),
        (b"    args.fusion.glu_op = GGML_GLU_OP_SWIGLU;", b"""    args.fusion.glu_op = GGML_GLU_OP_SWIGLU;
    counts[0] = ironmule_layout_calls();
    require(counts[0] >= 0);"""),
        (b"    auto direct = read_output(base, ids, ref);", b"""    auto direct = read_output(base, ids, ref);
    counts[1] = ironmule_layout_calls();
    require(counts[1] == counts[0]+1);"""),
        (b"    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));", b"""    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    counts[2] = ironmule_layout_calls();
    require(counts[2] == counts[1]);"""),
        (b"    auto warm = read_output(base, ids, ref);", b"""    auto warm = read_output(base, ids, ref);
    counts[3] = ironmule_layout_calls();
    require(counts[3] == counts[2]+8);"""),
        (b"    emit(times, sizeof(times));", b"""    counts[4] = ironmule_layout_calls();
    require(counts[4] == counts[3]+repeats);
    emit(times, sizeof(times));"""),
        (b"    make_weights(up, gate);", b"""    make_weights(up, gate);
    long long counts[3][5] = {};
    static_assert(sizeof(counts) == 120, "invalid counter frame");"""),
        (b"if (gpu) evaluate(up, gate,", b"if (gpu) evaluate(counts[trial], up, gate,"),
        (b"    require(std::fgetc(stdin)", b"""    if (gpu) emit(counts, sizeof(counts));
    require(std::fgetc(stdin)"""),
    )
    for anchor, replacement in edits:
        if worker.count(anchor) != 1:
            raise ValueError("ambiguous MMQ worker instrumentation")
        worker = worker.replace(anchor, replacement)
    return worker


def _service_workers():
    """Use the actual graph context definitions from the pinned header set."""
    worker = WORKER.read_bytes()
    candidate = _instrument(worker)
    anchor = b"struct ggml_cuda_stream_context {};"
    if worker.count(anchor) != 1:
        raise ValueError("ambiguous graph context")
    return {name: raw.replace(anchor, b'#include "ggml-cuda/graph.cuh"')
            for name, raw in (("stock", worker), ("candidate", candidate))}


def _check_counts(arm, required):
    if not required:
        if "layout_counts" in arm:
            raise ValueError("unexpected MMQ execution counters")
        return
    # A new process starts at zero. Capturing the node must not execute it.
    n = 1 + 8 + layout_oracle.REPEATS
    expected = [[start, start+1, start+1, start+9, start+n] for start in (0, n, 2*n)]
    if encode(arm.get("layout_counts")) != encode(expected):
        raise ValueError("inconsistent MMQ execution counters")


def _extract_counts(raw):
    size = 3*_COUNT_ROW.size
    if len(raw) < size:
        raise ValueError("missing MMQ counter frame")
    counts = [list(row) for row in _COUNT_ROW.iter_unpack(raw[-size:])]
    _check_counts({"layout_counts": counts}, True)
    return raw[:-size], counts


def _prepare(study, tree, traces, *, protocol):
    from . import verify_generations

    if protocol not in ("mmq-layout.v1", "mmq-layout.v2", SERVICE):
        raise ValueError("unknown MMQ layout protocol")
    instrumented = protocol != "mmq-layout.v1"
    proof = verify_generations.verify(study)
    parent = proof["reported_winner"]
    passed = [t for t in proof["trials"] if t["status"] == "passed" and t["event"] == parent]
    if not parent or len(passed) != 1 or "strategy" in passed[0]:
        raise ValueError("this probe requires a verified parent with upstream MMQ")
    headers = _headers(tree)
    if not traces.is_file() or traces.stat().st_size > 8*1024*1024:
        raise ValueError("missing or oversized trace archive")
    raw = traces.read_bytes()
    data = json.loads(raw)
    if (type(data) is not dict or set(data) != {"train", "holdout"}
            or any(type(t) is not list or not 1 <= len(t) <= 256 for t in data.values())):
        raise ValueError("invalid routing trace groups")
    cases, tables = layout_oracle.cases(data)
    plan = expert_layout.search(data["train"], data["holdout"])
    if not plan["emit"]:
        raise ValueError("held-out layout veto")
    worker = WORKER.read_bytes()
    if sha(worker) != _WORKER_SHA256:
        raise ValueError("unexpected MMQ worker source")
    if instrumented:
        from ironmule import layout_codegen
        candidate = layout_codegen.generate(headers[TARGET], tuple(plan["bits"]))
        harness = _instrument(worker)
    else:
        candidate = expert_layout.generate(headers[TARGET], tuple(plan["bits"]))
        harness = worker
    if protocol == SERVICE:
        workers = _service_workers()
        worker, harness = workers["stock"], workers["candidate"]
    info = {"protocol": protocol, "parent": parent, "parent_shape": passed[0]["shape"],
            "traces_sha256": sha(raw), "fixture_sha256": sha(tables.tobytes()), "cases": cases,
            "inputs": "synthetic", "layout": plan, "headers_sha256": HEADERS, "worker_sha256": sha(worker),
            "control_sha256": sha(headers[TARGET]), "candidate_sha256": sha(candidate),
            "flags": list(SERVICE_FLAGS if protocol == SERVICE else FLAGS)}
    if instrumented:
        info.update(candidate_worker_sha256=sha(harness))
    return info, tables, headers, candidate, {"stock": worker, "candidate": harness}


def _run(command, root, *, payload=b"", timeout=60, device=False, libraries=None):
    env = {"PATH": os.environ.get("PATH", os.defpath), "HOME": str(root), "TMPDIR": str(root), "LC_ALL": "C"}
    if libraries is not None:
        env["LD_LIBRARY_PATH"] = str(libraries)
    if not device:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    elif "CUDA_VISIBLE_DEVICES" in os.environ:
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    with subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          start_new_session=True) as child:
        try:
            result = child.communicate(payload, timeout=timeout)[0]
        finally:
            # A compiler may exit while one of its descendants keeps the pipe open.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
    return result


def _build(root, headers, candidate, workers, *, instrumented):
    flags = SERVICE_FLAGS if instrumented else FLAGS
    compiler = shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("the layout experiment requires NVCC")
    compiler = Path(compiler).resolve()
    version = _run([compiler, "--version"], root, timeout=15).decode()
    match = re.search(r"release ([0-9.]+), V([0-9.]+)", version)
    if not match:
        raise ValueError("unidentified CUDA compiler")
    for name, body in headers.items():
        p = root / name
        p.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
        p.write_bytes(body)
    hashes = {}
    for key, header in (("stock", headers[TARGET]), ("candidate", candidate)):
        (root / TARGET).write_bytes(header)
        (root / WORKER.name).write_bytes(workers[key])
        _run([compiler, *flags, WORKER.name, "-o", key], root, timeout=120)
        hashes[key] = sha((root / key).read_bytes())
    return {"nvcc": match[2], "binaries": hashes}


def _dual_layout(layout):
    if "dual" not in layout:
        return False
    if layout["dual"] is not True or "short_bits" not in layout:
        raise ValueError("dual MMQ requires both routed layouts")
    return True


def _receipt(info, result, hashes):
    device = result["hardware"] is not None
    if device:
        hw = result["hardware"]
        if (hw["cc"] != "8.6" or not DIGEST.fullmatch(hw["device_sha256"]) or not hw["driver"]
                or not hw["gpu"] or hw["vram_mib"] <= 0):
            raise ValueError("invalid device identity")
    binaries = result["build"]["binaries"]
    if (set(binaries) != {"stock", "candidate"} or len(set(binaries.values())) != 2
            or not all(DIGEST.fullmatch(v) for v in binaries.values())
            or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", result["build"]["nvcc"])):
        raise ValueError("invalid MMQ build receipt")
    layout = info["layout"]
    summary = layout_oracle.comparisons(result["periods"], tuple(layout["bits"]), hashes, device,
                                        dual=_dual_layout(layout))
    counted = device and info["protocol"] in ("mmq-layout.v2", SERVICE)
    for period in result["periods"]:
        for arm in period:
            _check_counts(arm, counted and arm["name"] == "B")
    if counted:
        summary["layout_launches_per_candidate"] = 3*(1 + 8 + layout_oracle.REPEATS)
    return summary


def _summary(info, tables, result, blobs):
    summary = _receipt(info, result, {k: sha(v) for k, v in blobs.items()})
    layout_oracle.check_numerics(blobs, layout_oracle.expected(tables), summary["device_evaluated"])
    return summary


def _experiment(work, tables, headers, candidate, workers, device, bits, *, instrumented, dual=False):
    hardware = cuda_dream._hardware() if device else None
    if device and hardware["cc"] != "8.6":
        raise ValueError("MMQ probe requires one SM86 device")
    build = _build(work, headers, candidate, workers, instrumented=instrumented)
    periods, reference = [], None
    for order in (layout_oracle.ORDERS if device else (("A", "B"),)):
        arms = []
        for name in order:
            if device and cuda_dream._hardware() != hardware:
                raise ValueError("changed CUDA device")
            key = "candidate" if name == "B" else "stock"
            binary = work / key
            if sha(binary.read_bytes()) != build["binaries"][key]:
                raise ValueError("MMQ worker replaced")
            raw = _run([binary, "--device" if device else "--host"], work,
                       payload=tables.tobytes(), device=device)
            arm = {"name": name}
            if instrumented and device and name == "B":
                raw, arm["layout_counts"] = _extract_counts(raw)
            timings, blobs = layout_oracle.parse(raw, hardware)
            layout_oracle.arm_medians(timings, name, bits, device, dual=dual)
            if reference is not None and reference != blobs:
                raise ValueError("MMQ output bits differ")
            reference = blobs
            arms.append({**arm, "timings": timings, "outputs": {k: sha(v) for k, v in blobs.items()}})
        periods.append(arms)
    return {"hardware": hardware, "build": build, "periods": periods}, reference


def _event(report):
    hardware = report["measurements"]["hardware"]
    return ("cuda.layout.micro" if hardware else "cuda.layout.offline",
            {"parent": report["proposal"]["parent"], "hardware": hardware})


def run(study, tree, traces, output, *, device=False, instrumented=False):
    protocol = SERVICE if instrumented else "mmq-layout.v1"
    info, tables, headers, candidate, workers = _prepare(study, tree, traces, protocol=protocol)
    output.mkdir(mode=0o700, exist_ok=False)
    with tempfile.TemporaryDirectory() as work:
        bits = tuple(info["layout"]["bits"])
        result, blobs = _experiment(Path(work), tables, headers, candidate, workers, device, bits,
                                    instrumented=instrumented)
    report = {"proposal": info, "measurements": result, "summary": _summary(info, tables, result, blobs)}
    db = experience.Memory(output / "experience")
    db.append(*_event(report), report, artifacts=blobs)
    db.export(output / "experience.zip")
    (output / "report.json").write_bytes(encode(report))
    return replay(study, tree, traces, output)


def replay(study, tree, traces, output):
    """Recompute provenance, cases, arithmetic and comparisons without running native code."""
    raw = (output / "report.json").read_bytes()
    report = json.loads(raw)
    protocol = report["proposal"]["protocol"]
    info, tables, *_ = _prepare(study, tree, traces, protocol=protocol)
    kind, scope = _event(report)
    with tempfile.TemporaryDirectory() as work:
        db = experience.Memory(Path(work) / "read")
        if db.import_file(output / "experience.zip") != 1 or db.verify()["entries"] != 1:
            raise ValueError("expected a single layout observation")
        row, = db.entries(kind=kind, scope=scope)
        if encode(row["payload"]) != raw or encode(report["proposal"]) != encode(info):
            raise ValueError("layout report or source mismatch")
        blobs = {name: db.read_artifact(row["id"], name) for name in row["artifacts"]}
        summary = _summary(info, tables, report["measurements"], blobs)
        if encode(summary) != encode(report["summary"]):
            raise ValueError("layout replay mismatch")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "tree", "traces"):
        p.add_argument(name, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", type=Path, help="link both programs and compare only the CPU data paths")
    mode.add_argument("--device", type=Path, help="test synthetic tensors on one isolated SM86 device")
    mode.add_argument("--replay", type=Path, help="verify the retained numerical and timing evidence on CPU")
    p.add_argument("--instrumented", action="store_true",
                   help="test the service candidate with a per-launch device counter")
    args = p.parse_args()
    if args.replay and args.instrumented:
        p.error("replay derives instrumentation from the verified report")
    inputs = (args.study, args.tree, args.traces)
    if args.replay:
        result = replay(*inputs, args.replay)
    else:
        result = run(*inputs, args.device or args.offline, device=bool(args.device), instrumented=args.instrumented)
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
