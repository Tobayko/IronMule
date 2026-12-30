"""A single-use forward test of the objective selected by Dream."""

import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from statistics import mean

from ironmule import decision_training as training
from ironmule._experience_store import encode, sha

from . import dream_down101_memory as parent
from . import dream_regret102_worker as worker
from .dream_match import need

p, proof = parent.p, parent.study.proof
private = parent.study.private
PARENT = "d7e54a1bdd15dfbd29e0be3ae0fa5cd9458bba9de5e69bb6ee4353699c2891b2"
PINS = {
    "inputs.json": worker.INPUTS,
    "protocol.md": "2e47f3cc77a9d3ddcc4c241844b97f33bc91699a4e56a312f482385097e87d62",
    "fixtures.md": "4494c4cda99057a1342828fdd88d1d435cd2bc89c2d8fe4a5f071288b7258824",
    **{f"train-{k}": parent.PINS["train-" + k] for k in ("reader.json", "stock.json")},
    **{f"prior-{k}": parent.PINS[k] for k in ("reader.json", "stock.json")},
}


def panel(blobs, prefix):
    rows = []
    for case, layers in parent.study.streams(
        blobs[prefix + "reader.json"], blobs[prefix + "stock.json"]
    ):
        n = len(layers[0]) // 8
        _, columns, _, _ = parent.study.cuda.geometry(n)
        need(len(layers) == 3 and all(len(v) == 8 * n for v in layers), "layer or size")
        y = []
        for ids in layers:
            table, hist = parent.study.previous.predict.table(ids)
            need(len(table) == columns, "bad tile table")
            y.append(Fraction(columns - hist[0], columns))
        group = prefix + case[0] + str(case[1])
        rows.append(
            (
                group + "-" + str(n),
                group,
                (n, case[0] == "copy" and case[1] >= 3),
                tuple(y),
            )
        )
    need(
        [r[2] for r in rows]
        == [(298, False)] * 3 + [(298, True)] * 3 + [(55, False), (26, False)] * 2,
        "panel order",
    )
    return tuple(rows)


def predict(rows, context, content):
    eligible = [
        r[-1]
        for r in rows
        if r[2][0] == context[0] and (not content or context == r[2])
    ]
    need(eligible, "no training support")
    return tuple(map(mean, zip(*eligible, strict=True)))


def fit(panels):
    estimators = {
        "layer": lambda rows, x: predict(rows, x, False),
        "content": lambda rows, x: predict(rows, x, True),
    }
    answer = training.select(panels, estimators)
    need(
        answer["observations"] == 60 and answer["groups"] == 16,
        "different training budget",
    )
    rows = sum(panels, ())
    answer["forecasts"] = {
        name: [[str(x) for x in fn(rows, r[2])] for r in panels[0]]
        for name, fn in estimators.items()
    }
    return answer


def plan(folder):
    blobs = {k: proof.pinned(folder, k, v) for k, v in PINS.items()}
    scope = p.scope(
        "regret102_study",
        "regret102_worker",
        "regret102_panel",
        "down101_study",
        "down101_memory",
        "tile_review",
        "tile_predict",
        "router_worker",
        "router_audit",
        "router_trace",
    )
    scope["ironmule/decision_training.py"] = sha(Path(training.__file__).read_bytes())
    fixed = {
        "scope": scope,
        "prior": PARENT,
        "pins": PINS,
        "fit": fit(tuple(panel(blobs, k) for k in ("train-", "prior-"))),
        "reader": worker.trace.PRIVATE,
        "jobs": list(worker.panel.jobs(True)),
        "calls_per_rule": 70,
        "forecast_target": "active_fraction",
        "device": False,
        **p.plan.DENY,
    }
    return fixed, blobs


def deps(db):
    row = p.plan.record(db, "down101_lesson")
    need(
        row
        and sha(encode(row["payload"])) == PARENT
        and row["payload"]["retire"]
        and row["payload"]["regret_audit"]["next"]
        == "compare_training_regret_to_forecast_loss"
        and not any(row["payload"][k] for k in p.plan.DENY),
        "missing V101 diagnostic",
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
        p.claim(db, "regret102_claim", fixed["scope"], fixed, links)
    folder = store / "regret102"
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
