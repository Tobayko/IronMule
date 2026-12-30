"""One private CPU follow-up to a reproducible parent diagnosis.

Default mode only replays. A crash after claiming a sweep leaves it spent.
Transfer receipts require a separately trusted manifest digest. This code
has no cloud adapter or authority to install its suggestion.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_parent_replay as parents
from . import dream_take as design
from . import dream_take_forecast as forecast
from . import dream_take_review as grade
from . import generation_bundle as bundle
from . import pair_first_worker as probe

need = grade.need
BASE = Path(__file__).resolve().parents[2]
CLAIM = "dream.take.sweep"
PREDICT = "dream.take.prediction"
RESULT = "dream.take.review"
SOURCES = (
    "lab/portable_gpu/dream_parent.py",
    "lab/portable_gpu/dream_take.py",
    "lab/portable_gpu/dream_take_worker.py",
    "lab/portable_gpu/pair_first_worker.py",
    "lab/portable_gpu/paired_35b.py",
    "ironmule_product/worker.py",
    "ironmule_product/ggml_bridge.py",
    "ironmule/ggml_engine.py",
    "ironmule/gguf_tokenizer.py",
)


def sources():
    return {f: sha((BASE / f).read_bytes()) for f in SOURCES}


def manifest(programs, files):
    return (
        encode(
            {
                "sources": programs,
                "plan": design.PLAN,
                "model": probe.MODEL,
                "files": {k: sha(files[k]) for k in grade.FILES},
            }
        )
        + b"\n"
    )


def _transfer(folder, pin, programs):
    raw = bundle._read(folder / "manifest.json", 1 << 15)
    need(sha(raw) == pin, "receipt manifest digest")
    files = {f: bundle._read(folder / f, 1 << 20) for f in grade.FILES}
    need(raw == manifest(programs, files), "different worker or receipt")
    return files


def _collect(model, programs, commit):
    libs = str(Path(os.environ["LLAMA_CPP_LIB_PATH"]).resolve(strict=True))
    bindings = str(Path(os.environ["IRONMULE_GGML_BINDINGS"]).resolve(strict=True))
    files = {}
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            "HOME": tmp,
            "PATH": os.defpath,
            "PYTHONPATH": str(BASE),
            "PYTHONNOUSERSITE": "1",
            "IRONMULE_GGML_BINDINGS": bindings,
            "LLAMA_CPP_LIB_PATH": libs,
            "LD_LIBRARY_PATH": libs,
            "IRONMULE_GGML_GPU_LAYERS": "0",
            "CUDA_VISIBLE_DEVICES": "-1",
            "IRONMULE_GGML_REDUCTION_TRIAL": "1",
            "IRONMULE_GGML_PACK": "0",
            "IRONMULE_PILOT": "0",
            "IRONMULE_KG": "0",
            "IRONMULE_W4": "0",
            "IRONMULE_GGML_SEQS": "16",
            "IRONMULE_GGML_SEQ_CTX": "1024",
            "IRONMULE_GGML_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        }
        for seed in grade.SEEDS:
            for order in grade.ORDERS:
                need(sources() == programs, "worker drift")
                cmd = [
                    sys.executable,
                    "-B",
                    "-m",
                    "lab.portable_gpu.dream_take_worker",
                    str(model),
                    str(seed),
                    ",".join(order),
                ]
                task = subprocess.run(
                    cmd,
                    cwd=BASE,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    timeout=450,
                    check=True,
                )
                files[f"{seed}-{order[0]}.json"] = task.stdout
                if len(files) == 1:
                    commit(task.stdout)
                need(sources() == programs, "worker drift")
    return files


def _parent(root, memory):
    expected = parents.replay(journal=root)
    need(
        encode(expected["next_experiment"]) == encode(design.PLAN)
        and design.PLAN["max_sweeps"] == 1,
        "no current hypothesis",
    )
    (record,) = [
        r
        for r in memory.entries(kind="parent.analysis")
        if not r["imported"] and encode(r["payload"]) == encode(expected)
    ]
    return record["id"]


def _records(memory, kind):
    rows = list(memory.entries(kind=kind))
    need(
        len(rows) <= 1 and all(not row["imported"] for row in rows),
        "foreign or duplicate sweep",
    )
    return rows


def _study(memory, parent, model, native, tokenizer, *, run, receipts, pin):
    programs = sources()
    verifier = {
        "review": sha(Path(grade.__file__).read_bytes()),
        "forecast": sha(Path(forecast.__file__).read_bytes()),
    }
    scope = {
        "model": probe.MODEL,
        "native": native,
        "sources": programs,
        **verifier,
        "plan": sha(encode(design.PLAN)),
    }
    claims = _records(memory, CLAIM)
    completed = _records(memory, RESULT)
    predictions = _records(memory, PREDICT)
    if claims:
        claim = claims[0]
        need(
            claim["scope"] == scope
            and claim["dependencies"] == [parent]
            and claim["payload"] == design.PLAN
            and not claim["artifacts"],
            "different CPU study",
        )
        need(completed and predictions, "spent sweep without complete evidence")
        previous = completed[0]
        need(
            previous["scope"] == scope
            and previous["dependencies"] == [predictions[0]["id"]]
            and set(previous["artifacts"]) == set(grade.FILES),
            "incomplete review",
        )
        files = {f: memory.read_artifact(previous["id"], f) for f in grade.FILES}
        if receipts:
            need(_transfer(receipts, pin, programs) == files, "conflicting replay")
    else:
        need(
            not completed and not predictions and (run or receipts is not None),
            "missing CPU observation",
        )
        if receipts:
            files = _transfer(receipts, pin, programs)
        # Write the immutable claim before launching even one worker.
        record = memory.append(CLAIM, scope, design.PLAN, dependencies=[parent])

        def commit(first):
            initial = grade.check_block(
                first, grade.SEEDS[0], grade.ORDERS[0], tokenizer, native
            )
            memory.append(
                PREDICT,
                scope,
                forecast.freeze(initial),
                artifacts={grade.FILES[0]: first},
                dependencies=[record],
            )

        if run:
            files = _collect(model, programs, commit)
        else:
            commit(files[grade.FILES[0]])
    (reservation,) = _records(memory, CLAIM)
    (prediction,) = _records(memory, PREDICT)
    need(
        prediction["scope"] == scope
        and prediction["dependencies"] == [reservation["id"]]
        and prediction["artifacts"] == {grade.FILES[0]: sha(files[grade.FILES[0]])},
        "different prediction evidence",
    )
    report = grade.review(files, tokenizer, native)
    report["forecast_review"] = forecast.check(prediction["payload"], report)
    report["manifest_sha256"] = sha(manifest(programs, files))
    need(
        sources() == programs
        and sha(Path(grade.__file__).read_bytes()) == scope["review"]
        and sha(Path(forecast.__file__).read_bytes()) == scope["forecast"],
        "runtime drift",
    )
    if not claims:
        memory.append(
            RESULT, scope, report, dependencies=[prediction["id"]], artifacts=files
        )
    memory.verify()
    (saved,) = _records(memory, RESULT)
    need(encode(saved["payload"]) == encode(report), "conflicting diagnosis")
    return report


def audit(model, store, *, run=False, receipts=None, pin=None):
    need(
        type(run) is bool
        and not (run and receipts is not None)
        and (receipts is None) == (pin is None)
        and store.absolute() == store.resolve(strict=True)
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and os.environ.get("IRONMULE_GGML_GPU_LAYERS") == "0",
        "CPU study mode",
    )
    from ironmule import ggml_binary
    from ironmule.gguf_tokenizer import GgufTokenizer

    model = model.resolve(strict=True)
    with model.open("rb") as f:
        need(
            hashlib.file_digest(f, "sha256").hexdigest() == probe.MODEL,
            "wrong tokenizer",
        )
    native = ggml_binary.identity()["sha256"]
    need(native.keys() == probe.CPU_LIBS, "unexpected backend")
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root = store / "experience"
        memory = Memory(root)
        parent = _parent(root, memory)
        with closing(GgufTokenizer(str(model))) as tokenizer:
            return _study(
                memory,
                parent,
                model,
                native,
                tokenizer,
                run=run,
                receipts=receipts,
                pin=pin,
            )
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--store", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--receipts", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    print(
        encode(
            audit(
                args.model,
                args.store,
                run=args.run,
                receipts=args.receipts,
                pin=args.sha256,
            )
        ).decode()
    )


if __name__ == "__main__":
    main()
