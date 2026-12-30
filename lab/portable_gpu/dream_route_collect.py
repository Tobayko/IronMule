"""One claim for three isolated CPU readers and one offline transcription."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_bridge_memory as previous
from . import dream_route_data as data
from . import dream_route_host as host
from . import dream_route_trace as trace
from .dream_match import need

p = previous.p
save = previous.collect.save
PARENT = "2652f4633327ed1666380bf9ef62bb8b7f805f34ae5ddd5ebdd181f11543949b"
BUILD = "3644e14635b455093aa160c3bb7c505ad993ad1020994d1bc57d5e657aec5e42"
WORKER = "3385b17084d1c4e508ea4120458ca2c4385085c8d3c891904bc29554d2e9106e"


def keys(mode):
    need(mode in trace.MODES, "unknown route mode")
    return [
        (s, k, i)
        for s in data.SEEDS
        for k, n in {
            **data.STEPS,
            **({"duplicate": 2} if mode == "swap" else {}),
        }.items()
        for i in range(n)
    ]


def parent(db):
    row = p.plan.record(db, "bridge_lesson")
    need(
        row
        and len(row["dependencies"]) == 2
        and sha(encode(row["payload"])) == PARENT
        and row["payload"]["proposal"]["target"] == "verify_physical_overlap",
        "missing bounded parent",
    )
    return row["id"]


def plan():
    host.old.read("dream_route_host.cpp", host.RUNNER)
    code = {
        **p.scope(
            "route_trace",
            "route_data",
            "route_host",
            "route_hypothesis",
            "route_collect",
            "bridge_memory",
            "bridge_build",
        ),
        "host_cpp": host.RUNNER,
        "source_panel": data.digest(p.ROOT / "kernel_profile.py"),
        "tokenizer": data.digest(p.ROOT.parent.parent / "ironmule/gguf_tokenizer.py"),
    }
    fixed = {
        "scope": code,
        "parent": PARENT,
        "full": data.FULL,
        "cpu_excerpt": data.EXCERPT,
        "blocks": [0, 1, 2, 3],
        "graph": data.archive.CAPTURE,
        "panel": trace.PANEL,
        "protocol": data.CONTRACT,
        "forecast": data.FORECAST,
        "cpu_reads": {m: [list(k) for k in keys(m)] for m in trace.MODES},
        "transcription_calls": 1,
        "host": WORKER,
        "manifest": BUILD,
        "modes": list(previous.cases.ARMS),
        "libraries": trace.LIBS,
        "binding": trace.BINDING,
        "model_generation": False,
        "gpu_calls": 0,
        "max_worker_seconds": 240,
        **p.plan.DENY,
    }
    return fixed


def validate_native(records):
    need(set(records) == set(trace.MODES), "missing controls")
    index = {}
    for mode, calls in records.items():
        need(
            [(r["seed"], r["wave"], r["step"]) for r in calls] == keys(mode),
            "unexpected workload",
        )
        index[mode] = {}
        for r in calls:
            name = r["seed"], r["wave"], r["step"]
            need(
                len(r["logits"]) == 2
                and len(r["layers"]) == (0 if mode == "clean" else 4),
                "missing stage",
            )
            index[mode][name] = r
            for layer in r["layers"]:
                ids = layer["ids"]
                stages = layer["stages"]
                need(
                    set(stages)
                    == set(trace.SHAPES) | {x + "_ids" for x in trace.PROJECT}
                    and all(
                        len(h) == 2 and all(len(v) == 64 for v in h)
                        for h in stages.values()
                    ),
                    "stage receipts",
                )
                for t in (0, 1):
                    need(
                        len(ids[t]) == len(set(ids[t])) == 8
                        and all(type(i) is int and i in range(256) for i in ids[t]),
                        "invalid top8",
                    )
                    digest = sha(b"".join(i.to_bytes(4, "little") for i in ids[t]))
                    need(
                        all(
                            stages[k][t] == digest
                            for k in ("topk", "gate_ids", "up_ids", "down_ids")
                        ),
                        "projection ranks",
                    )
    swaps = duplicates = exact = 0
    for name in keys("observe"):
        clean, real, rev = [index[m][name] for m in trace.MODES]
        need(clean["logits"] == real["logits"], "observer changed native result")
        for a, b in zip(real["layers"], rev["layers"], strict=True):
            need(a["ids"] == b["ids"][::-1], "sequence exchange changed ranks")
            swaps += 1
            exact += int(all(a["stages"][k] == v[::-1] for k, v in b["stages"].items()))
    for key, r in index["swap"].items():
        if key[1] == "duplicate":
            for layer in r["layers"]:
                need(layer["ids"][0] == layer["ids"][1], "duplicate missed")
                duplicates += 1
    need(swaps == 40 and duplicates == 16, "wrong controls")
    return {
        "unchanged_logits": 20,
        "exchanged_layers": swaps,
        "exchanged_all_stage_bits": exact,
        "duplicate_layers": duplicates,
        "forced_steps": 10,
    }


def collect(store, model, profile, worker):
    data.validate(model)
    need(
        data.digest(profile) == data.archive.CAPTURE
        and data.digest(worker) == WORKER
        and not worker.is_symlink()
        and not model.stat().st_mode & 0o222,
        "not pinned",
    )
    exe = worker.read_bytes()
    need(sha(exe) == WORKER, "binary changed")
    fixed = plan()
    target = store / "routes"
    with p.locked(store) as db:
        last = parent(db)
        need(not p.plan.record(db, "route_claim"), "consumed")
        target.mkdir(mode=0o700)
        save(target / "plan.json", encode(fixed) + b"\n")
        p.claim(db, "route_claim", fixed["scope"], fixed, [last])
        captures = {}
        for mode in trace.MODES:
            folder = target / mode
            folder.mkdir(mode=0o700)
            env = {
                k: os.environ[k]
                for k in (
                    "PATH",
                    "TMPDIR",
                    "IRONMULE_GGML_BINDINGS",
                    "LD_LIBRARY_PATH",
                    "LLAMA_CPP_LIB_PATH",
                )
            }
            env.update(
                PYTHONPATH=str(p.ROOT.parent.parent),
                HOME=str(folder),
                CUDA_VISIBLE_DEVICES="-1",
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                PYTHONNOUSERSITE="1",
                IRONMULE_GGML_GPU_LAYERS="0",
                IRONMULE_GGML_PACK="0",
                IRONMULE_PILOT="0",
                IRONMULE_W4="0",
                IRONMULE_KG="0",
                IRONMULE_GGML_REDUCTION_TRIAL="1",
            )
            cmd = [
                sys.executable,
                "-B",
                "-c",
                "from lab.portable_gpu.dream_route_trace import run; from pathlib import Path; import sys; run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path.cwd())",
                str(model),
                str(profile),
                mode,
            ]
            subprocess.run(cmd, cwd=folder, env=env, check=True, timeout=240)
            captures[mode] = [
                json.loads((folder / f"{s}-{k}-{i}.json").read_bytes())
                for s, k, i in keys(mode)
            ]
            save(target / (mode + ".json"), encode(captures[mode]) + b"\n")
        control = validate_native(captures)
        save(target / "controls.json", encode(control) + b"\n")
        payload = bytearray()
        for key, row in zip(keys("observe"), captures["observe"], strict=True):
            seed, name, step = key
            raw = (target / "observe" / f"{seed}-{name}-{step}.bin").read_bytes()
            need(
                len(raw) == 4 * 16512 and sha(raw) == row["frame"],
                "changed native input",
            )
            payload.extend(raw)
        data.validate(model)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            save(path / "host", exe)
            (path / "host").chmod(0o500)
            out = host.bridge.run(
                ["./host", str(model)], path, payload=bytes(payload), timeout=240
            )
            save(target / "outputs.bin", out)
            need(len(out) == 40 * 198656, "transcription size")
        save(
            target / "receipt.json",
            encode({"input": sha(payload), "output": sha(out), "bytes": len(out)})
            + b"\n",
        )
    return control
