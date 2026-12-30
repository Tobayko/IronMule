"""Rebuild a sealed diagnostic and its negative learning result without inference."""

import json
from pathlib import Path

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_tile_build as build
from . import dream_tile_review as review
from .dream_match import need

study = review.study
p = study.p
predict = review.predict
PINS = {
    **study.PINS,
    "plan.json": "c44231a454283e86d3c0aae0906ec297fe7cee6bb54d4ce897efffccbf33b641",
    "stock.json": "73c44ac84c5f964a71ca8b1fcba249d1d58c84ef5b0e7110768a4142147879f8",
    "reader.json": "a2515957af9136412c567c106779f4b766b297e8f105e49374aacd011d6388a1",
    "integrated.json": "158e46ff55495928007cc2eb4a187bdb6219aac67660b0908d456669ff1a6dd2",
    "host.json": "2747354d69df97122bae19bf28b2def74c60b798a174d44d0b8201969e33dd5d",
    "probe.log": "4ffbea41561439e5196d27c326ff76787e8a27c0062c160cbb8f7db88db1e8e0",
    "independent.log": "35fd1c180458119a6794fafc7edf4cfd9dcaa7cde019e29c5b5e6c6252ec112a",
}


def corroborate(report, forecast, other):
    need(
        other["cpu_only"]
        and not other["timing"]
        and not other["gpu"]
        and other["probes_verified"] == 24
        and not any(other["swaps"].values()),
        "independent controls",
    )
    need(
        other["model"] == report["model"]
        and other["folds"] == forecast["folds"]
        and other["train"] == forecast["rows"]
        and other["prior"] == forecast["scores"]
        and other["forecast_supported"] == report["forecast_supported"],
        "independent predictor",
    )
    cases = report["cases"]
    need(
        other["rows"]
        == [[predict.sample(h) for h in c["histograms"]] for c in cases[:6]]
        and other["mixed"]
        == [[c["histograms"][:3], c["histograms"][3:]] for c in cases[6:]],
        "independent counts",
    )
    need(
        other["exceptions"] == [i for g in report["groups"] for i in g["exceptions"]]
        and other["family_brier"] == [g["loss"] for g in report["groups"]],
        "independent loss",
    )
    replay = report["replay"]
    alt = other["search"]
    need(alt["helps"] == replay["prior_supported"], "different decision")
    for a, b in (
        ("dream", "dream"),
        ("grid", "grid"),
        ("ucb", "cold_ucb"),
        ("random", "uniform"),
    ):
        need(
            alt["averages"][a] == [g["mean"][b] for g in replay["groups"]]
            and (
                b == "uniform" or alt["paths"][a] == [i for i, _ in replay["visits"][b]]
            ),
            "different replay",
        )


def check_build(files, pairs):
    isolated, unit, host, probe = [
        json.loads(files[k])
        for k in ("build.json", "integrated.json", "host.json", "probe.log")
    ]
    need(
        unit["stock"] == build.binding.STOCK
        and unit["j8"] == build.binding.J8
        and unit["unchanged"] == 128
        and not unit["device"]
        and not isolated["device"]
        and set(isolated["arms"]) == set(build.MODES),
        "unmatched compiler controls",
    )
    for k in build.gen.MODES:
        arm = isolated["arms"][k]
        count = probe["arms"][k]
        need(
            unit["arms"][k]["code"] == arm["code"]
            and arm["worker"] == sha(build.gen.program(k))
            and count["j8"] == (1016 if k.endswith("8") else 0)
            and count["j8"] + count["j16"] + count["empty"] == count["blocks"] == 9992,
            "wrong compiled arm",
        )
    key = ("copy", 0, 0, "stock", 0)
    frame = np.array(
        [predict.table(x)[0] for x in predict.copy(pairs[key])], dtype="<i4"
    ).tobytes()
    need(
        host["source"] == PINS["reader.json"]
        and host["key"] == list(key)
        and host["frame"] == sha(frame)
        and not host["device"]
        and host["synthetic_arithmetic"]
        and host["outputs_per_worker"] == 3 * 2384 * 512
        and set(host["hashes"]) == set(build.MODES)
        and len(set(host["hashes"].values())) == 1,
        "host evidence",
    )
    return {
        "unchanged": unit["unchanged"],
        "codes": {k: v["code"] for k, v in unit["arms"].items()},
        "host_only": True,
        "executed_on_device": False,
    }


def analyze(folder, forecast):
    files = {k: study.memory.read(folder / k, h) for k, h in PINS.items()}
    plan = study.plan(forecast)
    need(files["plan.json"] == encode(plan) + b"\n", "modified single-use plan")
    inputs = json.loads(files["inputs.json"])
    need(
        len(inputs) == len({r["prompt"] for r in inputs}) == 16
        and [r["case"] for r in inputs]
        == sorted([list(k) for k, _ in study.panel._tasks()])
        and all(
            r["lengths"][0] == study.panel.router.SIZES[r["case"][0]][r["case"][1]]
            and r["lengths"][1] >= 2
            for r in inputs
        ),
        "wrong prompts",
    )
    pairs = review.reconcile(
        json.loads(files["reader.json"]), json.loads(files["stock.json"])
    )
    report = review.report(pairs, forecast)
    corroborate(report, forecast, json.loads(files["independent.log"]))
    proof = {
        "protocol": PINS,
        "report": report,
        "build": check_build(files, pairs),
        "cpu_excerpt": True,
        "timing_eligible": False,
        **p.plan.DENY,
    }
    lesson = review.decide(report)
    lesson.update(evidence=sha(encode(proof)))
    return plan, {"evidence": proof, "lesson": lesson}, files


def verify(folder):
    old = folder / "v89"
    prior = json.loads((old / "branch.json").read_bytes())
    raw = study.memory.read(old / "v88" / "reader.json", predict.PIN)
    return analyze(folder, predict.predict(prior, raw))[1]


def remember(store, folder, *, restore=False):
    with p.locked(store) as db:
        parents, forecast = predict.proposal(db)
        need(restore is True or p.plan.record(db, "tile_claim"), "no tile claim")
        plan, result, files = analyze(folder, forecast)
        claim = p.plan.save(db, "tile_claim", plan["scope"], plan, parents)
        scope = p.scope("tile_memory", "tile_review")
        proof = p.plan.save(
            db, "tile_evidence", scope, result["evidence"], [claim, *parents], files
        )
        p.plan.save(
            db, "tile_lesson", scope, result["lesson"], [proof, claim, *parents]
        )
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(encode(verify(parser.parse_args().folder)).decode())
