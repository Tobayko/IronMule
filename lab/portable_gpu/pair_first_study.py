"""Offline review of two isolated pair-first CPU workers. No promotion or speed vote.

Read bounded receipts as data only. Reconstruct prompts and grades independently
of worker code. Attach the observations to a replayed suggestion in a private
journal, or validate an existing entry and its raw artifacts on restart.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from ironmule import experience
from ironmule._experience_store import encode, sha

from . import (
    generation_bundle,
    pair_first_guard,
    pair_first_history,
    paired_35b,
    paired_watch,
)

KIND = "cuda.mixed.pair_first.worker.cpu.v1"
_MODEL = "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517"
_STUDIES = ((44021, ("A", "B", "AA")), (44117, ("B", "A", "AA")))
_DESIGN = ((7, "first"), (7, "late"), (10, "first"), (10, "late"), (13, "first"), (2, "first"), (3, "first"))
_MIX = (6, 11, 0, 3, 12, 7, 2, 4, 8, 13, 1, 10, 5, 14, 9, 15)
_LIBS = {"llama_backend_init", "ggml_init", "ggml_backend_reg_count", "backend/CPU"}
_FILES = tuple(f"{seed}.json" for seed, _ in _STUDIES)
_SOURCES = ("lab/portable_gpu/pair_first.py", "lab/portable_gpu/pair_first_worker.py",
            "lab/portable_gpu/pair_first_history.py", "lab/portable_gpu/paired_35b.py",
            "lab/portable_gpu/strategy_probe.py", "ironmule_product/worker.py", "ironmule_product/ggml_bridge.py",
            "ironmule/ggml_engine.py", "ironmule/gguf_tokenizer.py", "ironmule/ggml_binary.py",
            "ironmule/factual_gate.py")


def _require(ok, label):
    if not ok:
        raise ValueError(f"unverified pair-first CPU study ({label})")


def _prompts(tokenizer, seed, four):
    copy, quality = paired_35b._workload(seed)
    tasks = next(batch for batch in copy if len(batch) == 4) if four else quality[0]
    rows = []
    for task in tasks:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": task.prompt}],
                                            add_generation_prompt=True, tokenize=True, enable_thinking=False)
        rows.append((task, len(ids), sha(encode(ids))))
    if four:
        return rows
    rows.sort(key=lambda r: r[1])
    return [rows[i] for i in _MIX]


def _answers(tokenizer, wave, tokens, prompts):
    _require(type(tokens) is list and len(tokens) == len(prompts)
             and wave["prompts"] == [p[2] for p in prompts]
             and wave["lengths"] == [p[1] for p in prompts], "prompt order")
    correct, outputs, early = [], [], []
    stops = set(tokenizer.eos_token_ids)
    for index, (ids, (task, _, _)) in enumerate(zip(tokens, prompts, strict=True)):
        _require(type(ids) is list and 2 <= len(ids) <= task.limit
                 and all(type(t) is int and 0 <= t < tokenizer.n_vocab for t in ids)
                 and not stops.intersection(ids[:-1]), "native token sequence")
        stopped = ids[-1] in stops
        _require(stopped or len(ids) == task.limit, "truncated answer")
        if stopped and len(ids) == 2:
            early.append(index)
        answer = tokenizer.decode(ids[:-1] if stopped else ids)
        outputs.append(sha(encode([ids, "stop" if stopped else "length", answer])))
        correct.append(bool(stopped and task.grade(answer)))
    _require(outputs == wave["outputs"], "stream or terminal")
    pair_first_guard.validate(wave, early_stops=early)
    return correct


def review(receipts, tokenizer, native):
    """Report each reference separately. Equal tokens do not imply correct answers."""
    _require(receipts.keys() == set(_FILES) and type(native) is dict and native.keys() == _LIBS
             and all(type(h) is str and len(h) == 64 and len(bytes.fromhex(h)) == 32
                     for h in native.values()), "CPU bindings")
    total = matches = 0
    grades = dict.fromkeys(("A", "B", "AA"), 0)
    controls = baseline = second = 0
    cases = []
    distinct = {role: {} for role in grades}
    for seed, order in _STUDIES:
        raw = receipts[f"{seed}.json"]
        _require(type(raw) is bytes and 0 < len(raw) <= 1 << 20, "receipt size")
        data = json.loads(raw, object_pairs_hook=paired_watch._unique_pairs)
        _require(raw == encode(data) + b"\n" and type(data) is dict
                 and data.keys() == {"seed", "model", "native", "cases"}
                 and data["native"] == native and data["model"] == _MODEL
                 and type(data["seed"]) is int and data["seed"] == seed, "receipt identity")
        prompts = {four: _prompts(tokenizer, seed, four) for four in (True, False)}
        _require(type(data["cases"]) is list and len(data["cases"]) == len(_DESIGN), "case count")
        for (split, release), group in zip(_DESIGN, data["cases"], strict=True):
            _require(type(group) is list and len(group) == 3, "control coverage")
            fixture = prompts[split == 3]
            width = len(fixture)
            outputs, counts, retired, correct = {}, {}, {}, {}
            for arm, pair in zip(order, group, strict=True):
                _require(type(pair) is list and len(pair) == 2, "arm")
                wave, ids = pair
                _require(type(wave) is dict and wave["arm"] == arm and wave["split"] == split
                         and wave["release"] == release, "arm order")
                marks = _answers(tokenizer, wave, ids, fixture)
                outputs[arm] = wave["outputs"]
                correct[arm] = sum(marks)
                grades[arm] += correct[arm]
                for prompt, mark in zip(wave["prompts"], marks, strict=True):
                    distinct[arm].setdefault(prompt, []).append(mark)
                counts[arm] = [wave["counts"]["calls"], wave["counts"]["rows"]]
                retired[arm] = next(e["retired"] for e in wave["trace"] if e["kind"] == "join")
            total += width
            equal = sum(a == b == c for a, b, c in zip(outputs["A"], outputs["B"], outputs["AA"], strict=True))
            controls += sum(a == c for a, c in zip(outputs["A"], outputs["AA"], strict=True))
            baseline += sum(a == b for a, b in zip(outputs["A"], outputs["B"], strict=True))
            second += sum(b == c for b, c in zip(outputs["B"], outputs["AA"], strict=True))
            matches += equal
            cases.append({"seed": seed, "split": split, "width": width, "release": release,
                          "pairs_and_rows": counts, "retired_before_join": retired, "equal": equal, "correct": correct})
    return {"scope": "isolated-cpu-worker-only", "serving_authorized": False, "performance_evidence": False,
            "model_sha256": _MODEL, "native": native, "cases": cases, "per_arm": total, "correct": grades,
            "different_prompts": len(distinct["B"]), "always_correct": {
                arm: sum(all(results) for results in answers.values()) for arm, answers in distinct.items()},
            "all_equal": matches, "controls_equal": controls, "candidate_equal_a": baseline,
            "candidate_equal_aa": second,
            "exact_and_correct": matches == total and all(n == total for n in grades.values())}


def _sources():
    repo = Path(__file__).resolve().parents[2]
    return b"".join(f"{sha((repo / name).read_bytes())}  {name}\n".encode() for name in _SOURCES)


def _suggestion(store, measurement, digest, memory):
    memory.verify()
    source, = [r for r in memory.entries(kind=pair_first_history.KIND) if r["scope"]["source"] == digest]
    _require(not source["imported"] and source["payload"].get("candidate") == "pair-first-v1", "local suggestion")
    advice = pair_first_history.derive(measurement, digest, store)
    _require(advice is not None and encode(source["payload"]) == encode(advice)
             and advice["scope"] == "isolated-probes-only" and advice["serving_authorized"] is False
             and advice["performance_evidence"] is False, "advice replay")
    return source["id"]


def _record(memory, source, scope, payload, artifacts, restart):
    """Persist observations only. An altered replay cannot replace the original."""
    refs = [source]
    existing = list(memory.entries(kind=KIND, scope=scope))
    if not existing and not restart:
        memory.append(KIND, scope, payload, artifacts=artifacts, dependencies=refs)
    memory.verify()
    row, = memory.entries(kind=KIND, scope=scope)
    _require(not row["imported"] and row["dependencies"] == refs
             and encode(row["payload"]) == encode(payload) and artifacts.keys() == row["artifacts"].keys()
             and all(memory.read_artifact(row["id"], key) == value for key, value in artifacts.items()),
             "stored CPU study")
    return row["payload"]


def _collect(model, pins):
    """Two fresh interpreters. No inherited secrets, loader overrides or provider access."""
    base = Path(__file__).resolve().parents[2]
    libs = Path(os.environ["LLAMA_CPP_LIB_PATH"]).resolve(strict=True)
    bindings = Path(os.environ["IRONMULE_GGML_BINDINGS"]).resolve(strict=True)
    files = {"pinned.sha256": pins}
    with tempfile.TemporaryDirectory(prefix="pair-first-") as private:
        env = {"HOME": private, "PATH": os.defpath, "PYTHONPATH": str(base), "PYTHONNOUSERSITE": "1",
               "LLAMA_CPP_LIB_PATH": str(libs), "LD_LIBRARY_PATH": str(libs),
               "IRONMULE_GGML_BINDINGS": str(bindings), "IRONMULE_GGML_GPU_LAYERS": "0",
               "IRONMULE_GGML_REDUCTION_TRIAL": "1", "IRONMULE_GGML_PACK": "0", "IRONMULE_PILOT": "0",
               "IRONMULE_W4": "0", "IRONMULE_KG": "0", "IRONMULE_GGML_SEQS": "16",
               "IRONMULE_GGML_SEQ_CTX": "1024", "IRONMULE_GGML_THREADS": "2", "CUDA_VISIBLE_DEVICES": "-1",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        for seed, _ in _STUDIES:
            _require(_sources() == pins, "pre-run worker drift")
            task = [sys.executable, "-B", "-m", "lab.portable_gpu.pair_first_worker", str(model.resolve()), str(seed)]
            result = subprocess.run(task, cwd=base, env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, check=True, timeout=840)
            _require(_sources() == pins, "post-run worker drift")
            files[f"{seed}.json"] = result.stdout
    return files


def _audit(model, store, measurement, digest, receipts, run):
    """With no receipt directory, require exact replay of a previously recorded study."""
    from ironmule import ggml_binary
    from ironmule.gguf_tokenizer import GgufTokenizer

    with model.open("rb") as stream:
        _require(hashlib.file_digest(stream, "sha256").hexdigest() == _MODEL, "pinned tokenizer")
    memory = experience.Memory(store / "load-advice")
    source = _suggestion(store, measurement, digest, memory)
    pins = _sources()
    native = ggml_binary.identity().get("sha256")
    scope = {"source": digest, "worker_sha256": sha(pins), "model": _MODEL, "native": native,
             "backend": "CPU", "scope": "offline-receipts-only"}
    names = (*_FILES, "pinned.sha256")
    if run and not list(memory.entries(kind=KIND, scope=scope)):
        _require(type(native) is dict and native.keys() == _LIBS, "non-CPU registry")
        artifacts = _collect(model, pins)
    elif receipts is None:
        row, = memory.entries(kind=KIND, scope=scope)
        artifacts = {k: memory.read_artifact(row["id"], k) for k in names}
    else:
        artifacts = {k: generation_bundle._read(receipts / k, 1 << 20) for k in names}
    _require(artifacts["pinned.sha256"] == pins, "worker source drift")
    with closing(GgufTokenizer(str(model))) as tokenizer:
        report = review({k: artifacts[k] for k in _FILES}, tokenizer, native)
    _require(ggml_binary.identity().get("sha256") == native and pins == _sources(), "review drift")
    return _record(memory, source, scope, report, artifacts, receipts is None and not run)


def audit(model, store, measurement, digest, receipts=None, *, run=False):
    """Serialize a study in the existing private state directory. Reuse an exact prior observation."""
    import fcntl

    _require(not (run and receipts is not None) and store.absolute() == store.resolve(strict=True),
             "study mode or state path")
    lock = os.open(store, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _audit(model, store, measurement, digest, receipts, run)
    finally:
        os.close(lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--measurement", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Run the CPU workers only when no observation exists")
    mode.add_argument("--receipts", type=Path, help="Review offline receipts. Default is journal replay only")
    args = parser.parse_args()
    print(encode(audit(args.model, args.store, args.measurement, args.sha256, args.receipts, run=args.run)).decode())


if __name__ == "__main__":
    main()
