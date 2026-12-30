"""One panel-blocked race behind the numerical and execution-path screen."""

import argparse
import sys
from math import log
from pathlib import Path
from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_strip100_probe as probe

plan, p, need = probe.plan, probe.p, probe.need
PROBE = "7f97b4c90734bd7c4f188578fb5ae849f6e2cca7ecc4d35cc754c67163006f84"
DESIGN = "f35dacec93ca225315e691b7485e29e9b4989fda4afe8df26b48441d29aae08f"
RULES = (0, 0.5, 1)


def screen(serial, kernel, d):
    cpu = {
        **serial["cpu"],
        "native": {**serial["cpu"]["native"], "backend/CPU": kernel["binary"]},
    }
    need(
        set(d) == {"scope", "cpu", "samples", *p.plan.DENY}
        and d["scope"] == sha(encode(probe.mandate()))
        and encode(d["cpu"]) == encode(cpu)
        and d["samples"].keys() == {str(n) for n in plan.ROWS}
        and all(d[k] is False for k in p.plan.DENY),
        "invalid numerical screen",
    )
    for n in plan.ROWS:
        probe.validate(serial, 0, n, "Q", d["samples"][str(n)])


def bind(db, folder, *, restore=False):
    rid, serial, kernel = probe.bind(db, folder, restore=restore)
    fixed = probe.mandate()
    need(restore or p.plan.record(db, "strip100_probe_claim"), "no numerical preflight")
    pid = p.plan.save(db, "strip100_probe_claim", fixed["scope"], fixed, [rid])
    blobs = {
        k: plan.proof.pinned(folder, k, v)
        for k, v in (("probe.json", PROBE), ("design.md", DESIGN))
    }
    d = plan.proof.training_history._json(blobs["probe.json"])
    screen(serial, kernel, d)
    checked = p.plan.save(
        db,
        "strip100_check",
        fixed["scope"],
        {
            "pins": {k: sha(v) for k, v in blobs.items()},
            "exposure": list(plan.ROWS),
            **p.plan.DENY,
        },
        [pid, rid],
        blobs,
    )
    return checked, serial, kernel


def mandate():
    return {
        "scope": p.scope(
            "strip100_native",
            "strip100_probe",
            "strip100_plan",
            "strip100_capture",
            "native_tiles",
            "native_profile",
            "native_cpu",
            "stream_reference",
            "wave_worker",
        ),
        "stock": probe.SERIAL,
        "probe": PROBE,
        "design": DESIGN,
        "plan": sha(encode(plan.mandate())),
        "trials": 64,
        **p.plan.DENY,
    }


def costs(block):
    first = {r["spec"][2]: r["rows"][0][3][0] for r in block}
    need(
        set(first) == set("ABCX")
        and all(type(t) is int and t > 0 for t in first.values()),
        "bad timing menu",
    )
    return {k: log(first[k] / min(first["A"], first["X"])) for k in "BC"}


def predict(table, n, w):
    need(
        n in plan.ROWS and w in RULES and table and any(row == n for row, _ in table),
        "unobserved shape",
    )
    return {
        k: (1 - w) * fmean(y[k] for _, y in table)
        + w * fmean(y[k] for row, y in table if row == n)
        for k in "BC"
    }


def fit(train):
    need(
        encode([[r["spec"] for r in b] for b in train])
        == encode(
            [[[panel, n, k] for k in arms] for panel, n, arms in plan.specs(True)]
        ),
        "training roster",
    )
    table = [(b[0]["spec"][1], costs(b)) for b in train]
    cv = []
    for w in RULES:
        errors = []
        for start in (0, 4):
            support = table[4 - start : 8 - start]
            for n, y in table[start : start + 4]:
                pred = predict(support, n, w)
                errors.extend(abs(y[k] - pred[k]) for k in "BC")
        cv.append(fmean(errors))
    best = RULES[cv.index(min(cv))]
    forecasts = {
        name: {str(n): predict(table, n, w) for n in plan.ROWS}
        for name, w in (("pooled", 0), ("shape", 1), ("dream", best))
    }
    picks = {
        name: {n: min(values, key=values.get) for n, values in panel.items()}
        for name, panel in forecasts.items()
    }
    return {
        "source": sha(encode(train)),
        "cv": cv,
        "local": best,
        "forecasts": forecasts,
        "choices": picks,
        **p.plan.DENY,
    }


def run(model, store, folder, receipts):
    fixed = mandate()
    with p.locked(store) as db:
        rid, serial, kernel = bind(db, folder)
        cpu = probe.environment(model, kernel, serial)
        need(not any(receipts.iterdir()), "foreign receipts")
        cid = p.claim(db, "strip100_claim", fixed["scope"], fixed, [rid])
    lib = probe.library(kernel["binary"])

    def save(name, data):
        with (receipts / (name + ".json")).open("xb") as f:
            f.write(encode(data) + b"\n")

    with plan.base.ref.backend(model) as (bridge, _):

        def stage(first):
            blocks = []
            for panel, n, arms in plan.specs(first):
                block = []
                for arm in arms:
                    print("begin", panel, n, arm, file=sys.stderr, flush=True)
                    rows = plan.execute(
                        bridge._engine, serial, panel, n, probe.invoke(lib, arm)
                    )
                    r = {"spec": [panel, n, arm], "rows": rows}
                    save(f"{panel}-{n}-{arm}", r)
                    probe.validate(serial, panel, n, arm, rows)
                    block.append(r)
                    print("verified", panel, n, arm, file=sys.stderr, flush=True)
                blocks.append(block)
            return blocks

        train = stage(True)
        weights = fit(train)
        with p.locked(store) as db:
            p.plan.save(db, "strip100_fit", fixed["scope"], weights, [cid, rid])
        save("fit", weights)
        print("committed", sha(encode(weights)), file=sys.stderr, flush=True)
        held = stage(False)
    need(
        cpu == probe.environment(model, kernel, serial)
        and fixed == mandate()
        and fit(train) == weights,
        "runtime drift",
    )
    return {
        "scope": sha(encode(fixed)),
        "cpu": cpu,
        "train": train,
        "fit": weights,
        "held": held,
        **p.plan.DENY,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model", "store", "folder", "receipts"):
        cli.add_argument("--" + arg, type=Path, required=True)
    print(encode(run(**vars(cli.parse_args()))).decode())
