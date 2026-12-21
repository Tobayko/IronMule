"""One private, restartable CUDA learning session for Qwen3.5-35B-A3B."""
from __future__ import annotations

import argparse
import fcntl
import os
import platform
import subprocess
import time
from pathlib import Path

from ironmule import dream, experience, reduction_policy, wave_policy
from ironmule._experience_store import encode, sha
from ironmule.ggml_engine import file_sha256

from . import paired_35b, paired_watch, reduction_build, reduction_session, trial_worker

ENV = {"IRONMULE_KG": "0", "IRONMULE_W4": "0", "IRONMULE_GGML_SEQS": "16",
       "IRONMULE_GGML_SEQ_CTX": "1024", "IRONMULE_GGML_GPU_LAYERS": "-1",
       "IRONMULE_GGML_PACK": "0", "IRONMULE_GGML_SHARED": "0", "IRONMULE_PILOT": "0",
       "IRONMULE_GGML_REDUCTION_TRIAL": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
CALIBRATION = "cuda.reduction.calibration"
PROPOSAL = "cuda.reduction.proposal"


def _write(path, obj):
    with path.open("xb") as f:
        f.write(encode(obj) + b"\n")
        f.flush()
        os.fsync(f.fileno())


def _hardware():
    raw = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,uuid,compute_cap,driver_version,memory.total",
        "--format=csv,noheader,nounits"], text=True, timeout=15)
    if len(raw.splitlines()) != 1:
        raise ValueError("the trial requires one dedicated GPU")
    name, uuid, cc, driver, memory = (s.strip() for s in raw.split(","))
    if not uuid.startswith("GPU-") or not name or not driver:
        raise ValueError("missing device identity")
    cpu = next(s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
               if s.startswith("model name"))
    return {"gpu": name, "device_sha256": sha(uuid.encode()), "cc": cc, "driver": driver,
            "vram_mib": int(memory), "cpu": cpu, "arch": platform.machine()}


def _scope(args):
    model = file_sha256(str(args.model))
    if model != paired_watch.MODEL_SHA256:
        raise ValueError("unexpected GGUF")
    root = Path(__file__).resolve().parents[2]
    scripts = {str(f.relative_to(root)): file_sha256(str(f))
               for name in ("ironmule", "ironmule_product") for f in (root / name).glob("*.py")}
    for path in (Path(__file__), Path(paired_watch.__file__), Path(paired_35b.__file__),
                 Path(trial_worker.__file__), Path(reduction_session.__file__), Path(reduction_build.__file__)):
        scripts[path.name] = file_sha256(str(path))
    for path in (root / "ironmule_devices.py", root / "ironmule_cli.py", root / "ironmule/quality_reference.txt",
                 dream.library_path(), Path(reduction_build.reduce_oracle.__file__)):
        scripts[path.name] = file_sha256(str(path))
    env = {k: v for k, v in os.environ.items() if k.startswith(("IRONMULE_", "GGML_"))
           and k not in ("IRONMULE_GGML_BINDINGS", "IRONMULE_EXPERIENCE_DIR")}
    return {"hardware": _hardware(), "model": paired_watch.MODEL, "gguf_sha256": model,
            "runtime": {"group_equal_prompts": os.environ.get("IRONMULE_TRIAL_GROUP_PREFILL") == "1",
                        "prefill_pair_limit": 2,
                        "python": platform.python_version(), "code_sha256": sha(encode(scripts)),
                        "bindings_sha256": file_sha256(str(args.bindings / "llama_cpp/llama_cpp.py")),
                        "environment_sha256": sha(encode(env)), "settings": ENV},
            "workloads": [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]}


def _binary(build):
    return {p.name: file_sha256(str(p)) for p in sorted((build / "bin").glob("lib*.so"))}


def _plan(memory, base, calibration):
    """Foreign reports and results from different workers cannot count as local trials."""
    memory.verify()
    grids, history, dependencies = {}, {}, []
    for row in memory.entries():
        if row["imported"]:
            continue
        if row["kind"] == CALIBRATION and row["scope"] == base:
            grids[row["id"]] = row["payload"]["timings"]
            dependencies.append(row["id"])
        elif row["kind"] == reduction_session.DECISION and all(row["scope"].get(k) == v for k, v in base.items()):
            record = row["payload"]
            if record["passed"] and reduction_session.withdrawn(memory, row["scope"], row["id"]):
                record = dict(record, passed=False)
            history[row["id"]] = record
            dependencies.append(row["id"])
        elif row["kind"] == reduction_session.REVOKE:
            for key in row["dependencies"]:
                if key in history:
                    # Do not reward a pass that was later withdrawn.
                    history[key] = dict(history[key], passed=False)
                    dependencies.append(row["id"])
    if calibration not in grids:
        raise ValueError("no measurements for the requested calibration")
    model = reduction_policy.train(grids.values(), history.values())
    model_id = memory.append(PROPOSAL, base, model, dependencies=dependencies)
    return model_id, model


def _measure(args, root, scope, identity, *, comparison=None):
    data = {"scope": scope, "rounds": []}
    if comparison is not None:
        data.update(comparison)
    settings = None
    for index, (order, seed) in enumerate(zip(paired_watch.ORDERS, paired_35b.SEEDS, strict=True)):
        period = {"seed": seed, "arms": []}
        data["rounds"].append(period)
        for name in order:
            print("starting", index, name, flush=True)
            if identity() != scope:
                raise ValueError("changed worker identity before measurement")
            target, compact = scope, name == "B"
            if comparison is None:
                worker = trial_worker.worker(args.model, args.state / "service", candidate=compact,
                                             timeout=args.timeout)
            else:
                from lab.portable_gpu import generation_build
                if name != "B":
                    compact = comparison["champion"] is not None
                    target = comparison["champion"] or dict(scope, binary=comparison["origin_binary"])
                worker = generation_build.worker(args.state, target, args.model, args.state / "service",
                                                 candidate=compact, timeout=args.timeout)
            with worker as url:
                deadline = time.monotonic() + args.timeout
                reduction_session.warmup(url, deadline)
                track = wave_policy.enabled(scope)
                before = trial_worker.after_wave(url, 1, deadline) if track else trial_worker.snapshot(url)
                paired_watch.check_worker(before, target, "B" if compact else name, 1)
                if settings is None:
                    settings = before["settings"]
                if before["settings"] != settings or before["argmax_on_device"] is not compact:
                    raise ValueError("unmatched plan or unexpected dispatch")
                options = {}
                if track:
                    def observe(completed, worker_url=url, end=deadline):
                        return trial_worker.after_wave(worker_url, completed + 1, end)

                    options["observe"] = observe
                result = paired_35b.run(url, seed, deadline=deadline, **options)
                after = trial_worker.snapshot(url)
            if after["settings"] != settings or identity() != scope:
                raise ValueError("worker changed during measurement")
            arm = {"name": name, "before": before, "after": after, "result": result}
            _write(root / f"{index}-{name}.json", arm)
            period["arms"].append(arm)
            print(index, name, result["metrics"]["aggregate"], result["quality"], flush=True)
    return data


def run(args):
    base = _scope(args)
    memory = experience.Memory(experience.directory(args.state))
    stamp = time.time_ns()
    root = args.state / str(stamp)
    root.mkdir(mode=0o700)
    log = root / "build.log"
    tree = args.bindings / "vendor/llama.cpp"
    library = args.build / "bin/libggml-cuda.so"
    print("calibrating", root.name, flush=True)
    reduction_build.build(tree, args.build, None, args.jobs, log)
    measured = reduction_build.probe(library)
    calibration = memory.append(CALIBRATION, base, {**measured, "at_ns": stamp, "binary": _binary(args.build)})
    _write(root / "calibration.json", measured)
    proposal, model = _plan(memory, base, calibration)
    _write(root / "model.json", model)
    shape = model["shape"]
    print("trained", model["training_rows"], "selected", shape, flush=True)
    if shape is None:
        return "exhausted"
    started = time.monotonic()
    try:
        source = reduction_build.build(tree, args.build, shape, args.jobs, log)
        checked = reduction_build.probe(library, shape)
        _write(root / "verification.json", checked)
        (root / "generated.cu").write_bytes(source)

        def identity():
            return {**_scope(args), "generated_sha256": sha(source), "shape": shape, "binary": _binary(args.build)}

        scope = identity()
        if any(scope[k] != v for k, v in base.items()):
            raise ValueError("worker changed during training")
        _write(root / "scope.json", scope)
        archive = _measure(args, root, scope, identity)
        _write(root / "archive.json", archive)
        key, verdict = reduction_session.decide(memory, archive, source=source, oracle=checked["oracle"],
                                               proposal=proposal, seconds=time.monotonic() - started)
        _write(root / "verdict.json", verdict)
        if verdict["passed"]:
            with reduction_session.serving(memory, scope, args.model, args.state / "service",
                                           identity=identity, timeout=args.timeout) as (_, active):
                if active != key:
                    raise RuntimeError("requalification or startup canary failed")
        print("decision", key, verdict["status"], flush=True)
        return verdict["status"]
    except Exception as exc:
        memory.append(reduction_session.DECISION, base,
                      {"shape": shape, "passed": False, "status": "error", "reason": type(exc).__name__,
                       "seconds": time.monotonic() - started}, dependencies=[proposal])
        raise
    finally:
        memory.export(root / "experience.zip")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "bindings", "build", "state"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--group-equal-prompts", action="store_true",
                        help="enable paired prefill for --legacy-independent (automatic for generations)")
    parser.add_argument("--rounds", type=int, choices=range(1, 19),
                        help="maximum additional trials, default until plateau (legacy default 1)")
    parser.add_argument("--evolve", action=argparse.BooleanOptionalAction,
                        help="learn combinations of MoE and scheduler edits after qualification (default on SM86)")
    parser.add_argument("--ttft", action="store_true",
                        help="target first-token latency with a 2%% throughput gain floor on SM86")
    parser.add_argument("--layout-traces", type=Path,
                        help="synthesize a paired SM86 Q4_K layout from held-out expert labels after G1")
    parser.add_argument("--require-column-map", action="store_true",
                        help="stop before specialization unless a mixed column map wins the layout screen")
    parser.add_argument("--continuous", action="store_true",
                        help="wait out plateau cooldowns and probe again until the trial budget is exhausted")
    parser.add_argument("--seed-evidence", type=Path, help="nominate the first shape from a historical HTTP pass")
    parser.add_argument("--prior-study", type=Path, help="replay a previous mixed study to choose a new experiment")
    parser.add_argument("--prior-sha256", help="trusted study SHA-256. Only rollback may supply hashes without paths")
    parser.add_argument("--four-study", type=Path, help="earlier independent study of four-way latency")
    parser.add_argument("--four-sha256", help="trusted SHA-256 of the earlier study")
    parser.add_argument("--action", choices=("learn", "status", "rollback", "serve"), default="learn")
    parser.add_argument("--resume-parent", action="store_true",
                        help="restart the verified parent on a new loopback URL after managed failure")
    parser.add_argument("--legacy-independent", action="store_true", help="reproduce isolated pre-generation trials")
    args = parser.parse_args()
    withdrawal = (args.action == "rollback" and args.prior_sha256 is not None
                  and args.prior_study is None and args.four_study is None)
    if not withdrawal and (args.prior_study is None) != (args.prior_sha256 is None):
        parser.error("--prior-study requires --prior-sha256 and vice versa")
    if not withdrawal and ((args.four_study is None) != (args.four_sha256 is None)
                           or args.four_study is not None and args.prior_study is None):
        parser.error("--four-study requires --four-sha256 and a pinned --prior-study")
    if args.prior_study is not None or withdrawal:
        if args.legacy_independent:
            parser.error("--prior-study requires generations")
        args.ttft = True
    if args.resume_parent and args.action != "serve":
        parser.error("--resume-parent requires --action serve")
    if args.require_column_map:
        if (args.action != "learn" or args.rounds not in (None, 1) or args.continuous
                or args.seed_evidence is not None):
            parser.error("--require-column-map needs one layout trial on a qualified local champion")
        args.rounds = 1
        args.ttft = True
    if args.layout_traces is not None:
        if args.action != "learn":
            parser.error("--layout-traces requires learning")
        args.ttft = True
    if args.ttft:
        if args.evolve is False or args.legacy_independent:
            parser.error("--ttft requires strategy evolution")
        args.evolve = True
    if args.continuous and (args.action != "learn" or args.legacy_independent):
        parser.error("--continuous requires generation learning")
    if args.rounds is None:
        args.rounds = 1 if args.legacy_independent else 18
    if args.legacy_independent and (args.action != "learn" or args.seed_evidence or args.evolve):
        parser.error("legacy trials do not manage champions or seed from archives")
    if not args.legacy_independent:
        args.group_equal_prompts = True
    args.state.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.environ.update(ENV, IRONMULE_TRIAL_GROUP_PREFILL=str(int(args.group_equal_prompts)),
                      IRONMULE_GGML_BINDINGS=str(args.bindings.resolve()),
                      LLAMA_CPP_LIB_PATH=str((args.build / "bin").resolve()))
    with (args.state / "dream.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.legacy_independent:
            from lab.portable_gpu import generations
            return generations.run(args)
        for _ in range(args.rounds):
            status = run(args)
            if status != "veto":
                return 1 if status == "invalid" else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
