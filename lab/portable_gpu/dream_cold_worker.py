"""Three process-isolated engines. Only one worker can execute during a wave."""

import argparse
import ctypes as C
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_cold as plan
from . import dream_prompt_worker as base

p, need, checkpoint = plan.p, plan.need, base.checkpoint


def run(e, tok, cell, witness):
    i, w, layout, _ = cell
    tasks = plan.panel(*cell)
    ids = {t.key: p.render(tok, t) for t in tasks}
    states = []
    decode = e._decode_batch

    def observe(b, outputs, **options):
        picks = decode(b, outputs, **options)
        if b.n_tokens > 8:
            for j in outputs:
                slot = int(b.seq_id[j][0])
                states.append(plan.proof.snapshot(e, slot))
        return picks

    if witness:
        witness.begin()
    with ExitStack() as stack:
        if i == 2:
            stack.enter_context(patch.object(e, "_decode_batch", observe))
        wave = base.measure(e, ids, tasks, layout)
    evidence = witness.end() if witness else []
    if witness:
        plan.proof.verify(evidence, plan.shapes(w, layout))
    need(len(states) == (8 if i == 2 else 0), "state count")
    return {"wave": wave, "states": states, "evidence": evidence}


def child(gguf, arm):
    parent = os.getppid()
    need(
        parent > 1
        and C.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0
        and os.getppid() == parent,
        "lost controller",
    )
    signal.alarm(800)
    header = p.trace.cpu(gguf, plan.BINS[arm])
    from ironmule.ggml_engine import GgmlEngine
    from ironmule.gguf_tokenizer import GgufTokenizer

    with (
        closing(GgufTokenizer(str(gguf))) as tok,
        closing(
            GgmlEngine(
                str(gguf),
                seqs=16,
                seq_ctx=1024,
                threads=2,
                speculate=False,
                kv_unified=False,
                flash_attn=True,
            )
        ) as e,
    ):
        need(
            not e.prefill_batch
            and not e.policy
            and not e._moe_ordered
            and os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
            and not any(k.startswith("IRONMULE_MOE_") for k in os.environ),
            "fixture",
        )
        witness = plan.proof.Witness() if arm == "C" else None

        def emit(obj):
            print(encode(obj).decode(), flush=True)
            os.kill(os.getpid(), signal.SIGSTOP)

        refs = base.trial.reference(e, tok, plan.tasks())
        emit({"header": header, "reference": refs})
        e.prefill_batch = True
        for step, (cell, _) in enumerate(plan.schedule()):
            need(sys.stdin.readline() == f"{step}\n", "request order")
            emit(run(e, tok, cell, witness))
        need(sys.stdin.readline() == "finish\n", "incomplete")
        need(p.trace.cpu(gguf, plan.BINS[arm]) == header, "changed machine")
    print("finished", flush=True)


def stop(proc):
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=10)
    proc.stdin.close()
    proc.stdout.close()


def exchange(proc, step=None):
    if step is not None:
        proc.stdin.write(f"{step}\n".encode())
        proc.stdin.flush()
        os.kill(proc.pid, signal.SIGCONT)
    line = proc.stdout.readline(2**19)
    need(line.endswith(b"\n"), "incomplete worker")
    if step == "finish":
        need(line == b"finished\n" and proc.wait(timeout=30) == 0, "aborted worker")
        return
    pid, status = os.waitpid(proc.pid, os.WUNTRACED)
    need(
        pid == proc.pid
        and os.WIFSTOPPED(status)
        and os.WSTOPSIG(status) == signal.SIGSTOP,
        "isolation",
    )
    packet = json.loads(line)
    need(encode(packet) + b"\n" == line, "worker payload")
    return packet


def execute(gguf, design, folder, candidate):
    raw = {"design": sha(encode(design)), "workers": {}, "waves": []}
    with ExitStack() as stack:
        procs = {}
        for arm in "ACX":
            env = {
                k: v
                for k, v in os.environ.items()
                if k
                in (
                    "PATH",
                    "PYTHONPATH",
                    "HOME",
                    "TMPDIR",
                    "PYTHONNOUSERSITE",
                    "PYTHONDONTWRITEBYTECODE",
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "CUDA_VISIBLE_DEVICES",
                    "IRONMULE_GGML_GPU_LAYERS",
                    "IRONMULE_GGML_BINDINGS",
                    "LLAMA_CPP_LIB_PATH",
                    "LD_LIBRARY_PATH",
                    "IRONMULE_GGML_REDUCTION_TRIAL",
                    "IRONMULE_GGML_PACK",
                    "IRONMULE_PILOT",
                    "IRONMULE_W4",
                    "IRONMULE_KG",
                    "IRONMULE_GGML_SEQS",
                    "IRONMULE_GGML_SEQ_CTX",
                    "IRONMULE_GGML_THREADS",
                )
            }
            if arm == "C":
                env["LLAMA_CPP_LIB_PATH"] = env["LD_LIBRARY_PATH"] = str(
                    candidate.resolve(strict=True)
                )
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    __spec__.name,
                    "--model",
                    str(gguf),
                    "--child",
                    arm,
                ],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            stack.callback(stop, proc)
            procs[arm] = proc
            packet = exchange(proc)
            raw["workers"][arm] = packet
            checkpoint(folder, "reference-" + arm + ".json", packet)
            need(
                len(packet["reference"]) == 30
                and all(row[-1] == "correct" for row in packet["reference"])
                and packet["reference"] == raw["workers"]["A"]["reference"]
                and packet["header"]["cores"] == raw["workers"]["A"]["header"]["cores"],
                "reference",
            )
        refs = {row[0]: row[2] for row in packet["reference"]}
        for step, (cell, order, pin) in enumerate(design["schedule"]):
            need(p.identity(plan.panel(*cell)) == pin, "enrollment")
            check = None
            for arm in order:
                start = time.monotonic_ns()
                packet = exchange(procs[arm], step)
                elapsed = time.monotonic_ns() - start
                row = {"step": step, "arm": arm, "wall": elapsed, **packet}
                raw["waves"].append(row)
                checkpoint(folder, f"wave-{len(raw['waves']):02}.json", row)
                wave = row["wave"]
                need(
                    wave["elapsed"] < elapsed <= design["deadline_ns"]
                    and all(
                        j["tokens"] == refs[k] and j["reason"] == "eos"
                        for k, j in wave["jobs"].items()
                    ),
                    "quality or deadline",
                )
                if check is None:
                    check = row["states"]
                need(check == row["states"], "state drift")
        for proc in procs.values():
            exchange(proc, "finish")
    return raw


def collect(gguf, store, candidate):
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        parents, design = plan.design(db)
        need(not plan.record(db, "claim"), "consumed claim")
        plan.save(db, "claim", design["trial"], design, parents)
        folder = store / "cold"
        folder.mkdir(mode=0o700)
        raw = execute(gguf, design, folder, candidate)
        need(plan.design(db)[1] == design, "changed code")
        checkpoint(folder, "complete.json", {"raw": sha(encode(raw))})
        return raw
    finally:
        os.close(fd)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--child", choices=list("ACX"))
    cli.add_argument("--store", type=Path)
    cli.add_argument("--candidate", type=Path)
    args = cli.parse_args()
    if args.child:
        child(args.model, args.child)
    else:

        def expired(*_):
            raise TimeoutError("cold study timeout")

        signal.signal(signal.SIGALRM, expired)
        signal.alarm(720)
        print(encode(collect(args.model, args.store, args.candidate)).decode())
