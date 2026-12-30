"""One bounded CPU study chained to the rejected first-take experiment.

Default is replay. Use an existing local take journal or restore the pinned
receipts first. A failed trial is never retried in that journal.
"""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from time import time_ns

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_lanes as plan
from . import dream_lanes_meta as meta
from . import dream_lanes_review as grade
from . import dream_take_study as prior
from . import generation_bundle

need = plan.require
BASE = prior.BASE
NAMES = ("claim", "validation", "forecast", "review")
FILES = ("training.json", "validation.json", "test.json")


def sources():
    files = [
        f"lab/portable_gpu/dream_lanes{suffix}.py"
        for suffix in ("", "_worker", "_meta", "_review", "_study")
    ]
    return {**prior.sources(), **{k: sha((BASE / k).read_bytes()) for k in files}}


def collect(model, index):
    with tempfile.TemporaryDirectory() as work:
        env = {
            "HOME": work,
            "PATH": os.defpath,
            "PYTHONPATH": str(BASE),
            "PYTHONNOUSERSITE": "1",
            "IRONMULE_GGML_GPU_LAYERS": "0",
            "CUDA_VISIBLE_DEVICES": "-1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "IRONMULE_GGML_THREADS": "2",
            "IRONMULE_GGML_REDUCTION_TRIAL": "1",
            "IRONMULE_GGML_PACK": "0",
            "IRONMULE_PILOT": "0",
            "IRONMULE_W4": "0",
            "IRONMULE_KG": "0",
        }
        for k in ("IRONMULE_GGML_BINDINGS", "LLAMA_CPP_LIB_PATH"):
            env[k] = str(Path(os.environ[k]).resolve(strict=True))
        env["LD_LIBRARY_PATH"] = env["LLAMA_CPP_LIB_PATH"]
        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "lab.portable_gpu.dream_lanes_worker",
                str(model),
                str(index),
            ],
            env=env,
            cwd=BASE,
            timeout=600,
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
        ).stdout


def _read(folder, pin):
    raw = generation_bundle._read(folder / "manifest.json", 1 << 16)
    need(sha(raw) == pin, "receipt pin")
    files = {f: generation_bundle._read(folder / f, 1 << 20) for f in FILES}
    header = json.loads(raw)
    need(raw == manifest(files, header["timeline"]), "receipt conflict")
    return files, header["timeline"]


def manifest(files, timeline):
    return (
        encode(
            {
                "sources": sources(),
                "timeline": timeline,
                "files": {k: sha(v) for k, v in files.items()},
            }
        )
        + b"\n"
    )


def _sequence(
    memory, scope, parent, design, tokenizer, *, producer=None, transfer=None
):
    records = [prior._records(memory, "lanes." + name) for name in NAMES]
    fresh = not any(records)
    need(fresh or all(records), "spent or partial lane study")
    need(not fresh or producer is not None or transfer is not None, "nothing to replay")
    files, events = transfer or ({}, [])
    if not fresh:
        producer = None
        existing = [record[0]["payload"]["clock"] for record in records]
        if transfer:
            need(encode(existing) == encode(events), "conflicting clocks")
        events = existing
        for item, name in zip(records[1:], FILES, strict=True):
            raw = memory.read_artifact(item[0]["id"], name)
            need(files.setdefault(name, raw) == raw, "conflicting receipt")

    def save(i, previous, data, start, artifacts):
        need(sources() == scope["sources"], "program changed")
        if producer:
            events.append([start, time_ns(), sha(encode(data))])
        s, e, h = events[i]
        need(
            type(s) is int
            and type(e) is int
            and 0 < s <= e
            and (not i or events[i - 1][1] < s)
            and h == sha(encode(data)),
            "precommit order",
        )
        payload = {"clock": events[i], "data": data}
        if fresh:
            return memory.append(
                "lanes." + NAMES[i],
                scope,
                payload,
                dependencies=[previous],
                artifacts=artifacts,
            )
        entry = records[i][0]
        need(
            entry["scope"] == scope
            and encode(entry["payload"]) == encode(payload)
            and entry["dependencies"] == [previous]
            and entry["artifacts"] == {k: sha(v) for k, v in artifacts.items()},
            "invalid lane journal",
        )
        return entry["id"]

    last = save(0, parent, design, time_ns(), {})
    groups = []
    frozen = []
    for index, (name, seeds) in enumerate(zip(FILES, plan.STAGES, strict=True)):
        start = time_ns()
        if producer:
            need(sources() == scope["sources"], "worker drift")
            files[name] = producer(index)
        groups.append(grade.grade(files[name], seeds, scope["native"], tokenizer))
        if index == 0:
            result = meta.precommit(*groups)
        elif index == 1:
            result = meta.select(*groups, *frozen)
        else:
            result = meta.evaluate(*groups, *frozen)
        last = save(index + 1, last, result, start, {name: files[name]})
        frozen.append(result)
    need(len(events) == 4, "timeline")
    memory.verify()
    return {
        "manifest": sha(manifest(files, events)),
        "timeline": events,
        "design": design,
        "initial": frozen[0],
        "frozen": frozen[1],
        "review": frozen[2],
        **plan.DENY,
    }


def audit(model, store, *, run=False, receipts=None, pin=None):
    need(
        type(run) is bool
        and not (run and receipts)
        and (pin is None) == (receipts is None),
        "mode",
    )
    previous = prior.audit(model, store)
    design = plan.intervention(previous)
    need(
        design["probe_limit"] == meta.SLOTS and design["charge_ns"] == meta.CHARGE,
        "comparison budget",
    )
    from ironmule import ggml_binary
    from ironmule.gguf_tokenizer import GgufTokenizer

    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        (anchor,) = prior._records(db, prior.RESULT)
        native = ggml_binary.identity()["sha256"]
        need(
            anchor["scope"]["native"] == native
            and encode(anchor["payload"]) == encode(previous),
            "different parent",
        )
        scope = {"sources": sources(), "native": native, "prior": plan.PRIOR}
        transfer = _read(receipts, pin) if receipts else None
        with closing(GgufTokenizer(str(model.resolve(strict=True)))) as tok:
            return _sequence(
                db,
                scope,
                anchor["id"],
                design,
                tok,
                producer=(lambda i: collect(model.resolve(strict=True), i))
                if run
                else None,
                transfer=transfer,
            )
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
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
