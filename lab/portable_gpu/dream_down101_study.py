"""One private CPU study. Forecast active work, never infer device speed."""

import os
import subprocess
import sys
from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_down101_cuda as cuda
from . import dream_down101_worker as worker
from . import dream_strip100_memory as parent
from . import dream_tile_review as previous
from .dream_match import need

p, proof = parent.p, parent.plan.proof
private = previous.study.private
PARENT = "6acc643c3f2fab751c8e02debd8e3ceae5832679391b5a0f2caae7a27f412355"
PINS = {
    "protocol.md": "6925a29625b0f490e1796846d709a0acb636073f1c0aea37fcc4f5783d61b93e",
    "forecast.md": "558672e88b5aac687c6a2f3c44e6c413c407ec8a2bc5535fbddab065dc59f755",
    "train-reader.json": "a2515957af9136412c567c106779f4b766b297e8f105e49374aacd011d6388a1",
    "train-stock.json": "73c44ac84c5f964a71ca8b1fcba249d1d58c84ef5b0e7110768a4142147879f8",
    "inputs.json": worker.INPUTS,
    "profile.json": cuda.PROFILE,
}
RULES = ("size", "layer", "content")


def streams(raw, plain):
    pairs = previous.reconcile(
        proof.training_history._json(raw), proof.training_history._json(plain)
    )
    for key in worker.panel.jobs(True):
        if key[-1]:
            continue
        row = pairs[key]
        rev = pairs[(*key[:-1], 1)]
        ids = previous.predict.ids(row)
        need(ids == previous.predict.ids(rev)[::-1], "unstable expert schedule")
        yield from (
            (key[:2], v)
            for v in ([previous.predict.copy(row)] if key[0] == "copy" else ids)
        )


def examples(raw, plain):
    rows = []
    for case, layers in streams(raw, plain):
        n = len(layers[0]) // 8
        j, columns, *_ = cuda.geometry(n)
        need(
            len(layers) == 3 and all(len(ids) == 8 * n for ids in layers),
            "wrong layer shapes",
        )
        values = []
        for ids in layers:
            specs, counts = previous.predict.table(ids)
            need(len(specs) == columns and len(counts) == j + 1, "invalid Q5_K table")
            values.append(1 - counts[0] / columns)
        rows.append((case, n, values))
    need([r[1] for r in rows] == [298] * 6 + [55, 26] * 2, "incomplete cases")
    return rows


def predict(rows, case, n, rule):
    need(rule in RULES and n in cuda.TARGETS, "unknown rule")
    support = [(k, v) for k, s, v in rows if s == n]
    if rule == "content" and n == 298:
        support = [(k, v) for k, v in support if (k[1] >= 3) == (case[1] >= 3)]
    need(support, "no comparable prompt")
    if rule == "size":
        return [fmean(x for _, v in support for x in v)] * 3
    return [fmean(v[l] for _, v in support) for l in range(3)]


def fit(rows):
    errors = {}
    for rule in RULES:
        residuals = []
        for case, n, out in rows:
            support = [r for r in rows if r[0] != case]
            forecast = predict(support, case, n, rule)
            residuals.extend(abs(y - f) for y, f in zip(out, forecast, strict=True))
        errors[rule] = fmean(residuals)
    return {
        "cv": errors,
        "rule": min(RULES, key=errors.get),
        "forecasts": {
            rule: [predict(rows, case, n, rule) for case, n, _ in rows]
            for rule in RULES
        },
    }


def plan(folder):
    blobs = {k: proof.pinned(folder, k, v) for k, v in PINS.items()}
    profile = proof.training_history._json(blobs["profile.json"])
    cuda.design(profile)
    training = examples(blobs["train-reader.json"], blobs["train-stock.json"])
    fixed = {
        "scope": p.scope(
            "down101_study",
            "down101_cuda",
            "down101_worker",
            "down101_panel",
            "tile_panel",
            "tile_review",
            "tile_predict",
            "router_trace",
            "router_worker",
            "router_audit",
        ),
        "prior": PARENT,
        "pins": PINS,
        "fit": fit(training),
        "jobs": list(worker.panel.jobs(True)),
        "reader": worker.trace.PRIVATE,
        "calls_per_rule": 40,
        "new_gpu_budget": 0,
        "forecast_target": "fraction_of_live_descriptors",
        "timing": False,
        **p.plan.DENY,
    }
    return fixed, blobs


def deps(db):
    row = p.plan.record(db, "strip100_lesson")
    need(
        row
        and sha(encode(row["payload"])) == PARENT
        and row["payload"]["retire"]
        and row["payload"]["audit"]["by_size"]["55"]["next"]
        == "profile_other_operators"
        and not any(row["payload"][k] for k in p.plan.DENY),
        "missing V100 veto",
    )
    return [row["id"]]


def launch(path, folder, model, job):
    need(job in ("reader", "stock"), "unknown job")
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
    if job == "reader":
        private(path)
        env.update(LD_LIBRARY_PATH=str(path), LLAMA_CPP_LIB_PATH=str(path))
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
    proc = subprocess.run(
        [sys.executable, "-B", "-m", worker.__name__, str(model), job],
        cwd=folder,
        env=env,
        check=True,
        timeout=540,
        stdout=subprocess.PIPE,
    )
    need(0 < len(proc.stdout) < 8 << 20, "unexpected record size")
    return proc.stdout


def collect(store, root, path, model):
    fixed, blobs = plan(root)
    private(path)
    with p.locked(store) as db:
        links = deps(db)
        need(list(db.entries())[-1]["id"] == links[0], "parent no longer current")
        p.claim(db, "down101_claim", fixed["scope"], fixed, links)
    folder = store / "down101"
    folder.mkdir(mode=0o700)

    def save(name, data):
        with (folder / name).open("xb") as f:
            f.write(data)

    save("plan.json", encode(fixed) + b"\n")
    for mode in ("stock", "reader"):
        save(mode + ".json", launch(path, folder, model, mode))
    private(path)
    again, files = plan(root)
    need(files == blobs and encode(again) == encode(fixed), "modified experiment")
