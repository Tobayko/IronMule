"""Retain the complete four-row CPU experiment and its failed transport."""

import zlib
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_origin212_memory as prior
from . import dream_packet214_worker as worker
from . import dream_packet215 as analysis
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
build = worker.build
plan = build.plan
PARENT = "658bbe84f3cdb86beb7b8bc73c89056cdc299ae3f2616b1d2c4af35b34894155"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in ("trial211.json", "reference.json", "source201.json", "ranks201.bin")
}
PINS = {
    "pre213.md": "1779f0dfbe836fe4ef46f8af78068310c37c43f5aa371c5e23d07a6df7c12736",
    "lesson212.json": "de133486ee063990e23da67031fead7fa705e0fd8a6ded3895de4566dfd3715f",
    "clock201.json": "b664ba40e644ace6f22da7215cde845bd78bd21226b3b48f41b78ec47c4578e7",
    "compiler213.json": "1c179859849f727aeecc6699117b077f3c9a082e4b5232a0fec18e6e5a5216d1",
    "plan213.json": "bb023c40e0d53969054c4939f18216802d5d6df8c674ea2d0381660bca746462",
    "exposure213.json": "bd09782b030c6871b171eb8669d6299cae11d0c37ae43b91d58d73cffa683f0f",
    "check.txt": "c15e697a401a81e184a614b7b69c6e6300cf3b39c2ec2ccf2a0735dcdbb69526",
    "fit.txt": "e432feb2de3008cf8a2d2e88b528bbc5b58a425e9928cb24a46f800548f51b31",
    "amend214.md": "b2916ac54b2ccb31d782b6e5398eaf25c4aa9c7e5d0262172d09174ca7ab8701",
    "supervisor214.json": "16fd5ad84e6dca48ce9260a62df5fe1daf3ac575706c3003605ee716c3ee9ef4",
    "transport214.json": "43cbe592488485751a9899bf2a5a7758510fe2c831aa0f700f9f2923b1107a33",
    "direct-check.txt": "b093c640346ac25102df566feac4e6e25e4d2dd415723332b852ccf0ef4702ea",
    "direct-left.txt": "78752dd9d1844aaf7e7764db78638a58b999d0b4b9939f1537af9799bbae09e3",
    "direct-right.txt": "8b2e10162182069572b5721152706d9c6af720e867e8a1d5c2c2fc8c485c945d",
    "direct-blind.txt": "7bf414723889e6a3100eeec2c873233a4a4bc58c503bb6674ced8fcacc2d1b02",
    "forecast.json": "9a82caedb42eb473152215607e0815063f86ed6a8b61fed2107d9db05d37b5cd",
    "metrics215.json": "e68da6977daec9528cc2a954f676052be7646defbc633fcdd9be2364f118aff7",
    "series215.z": "a0c2051553d7493740b6edf7a8cc430f7fae9c5be220749885d5c9390f4a16fa",
    "reasons215.json": "d9fbac84f23568ee71a799de75fdd48e97000a976f924d7d538d952af98fd5b6",
}
OTHER = {
    "lab/portable_gpu/dream_packet213.cpp": "274b390b4762ce86db96f308c1ec5cb10b73223ef80f123c0d900e4169de5024",
    "tests/engine/test_dream_packet213.py": "97daaa1708eb3b03a827bee52a4227ed8b8b6ed202630f58c4f38524af543d80",
    "lab/portable_gpu/dream_stream169.cpp": "a4dada05842b478ac3fb23ffa30a911577acb3017d901deb926a9efe8942e966",
    "lab/portable_gpu/dream_worker160.hpp": "ebed44695b5ff9687fd33ce6b2c4667ec45b87d321a69809d6bae05b8b7971ce",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def digest(row):
    return sha(encode(row) + b"\n")


def validate_series(raw, transport, menus):
    ranks, proof = raw["ranks201.bin"], raw["source201.json"]
    need(
        set(transport) == {"check", "fit", *("direct-" + s for s in worker.PHASES)},
        "unexpected series",
    )
    verified = {}
    for direct, stages in [(False, ("check", "fit")), (True, worker.PHASES)]:
        earlier = {}
        for stage in stages:
            name = ("direct-" if direct else "") + stage
            data = raw[name + ".txt"]
            row = transport[name]
            start = row["start"]
            arrival = row["delivery"]
            result = row["result"]
            history = dict(earlier)
            if stage in ("right", "blind"):
                history["forecast"] = PINS["forecast.json"]
            mode = "checked" if stage == "check" else "native"
            need(
                start
                == {
                    "binary": build.IMAGES[mode],
                    "mode": mode,
                    "previous": history,
                    "prior": PINS["amend214.md" if direct else "pre213.md"],
                    "schedule": menus[stage],
                }
                and arrival["stdout"] == sha(data)
                and arrival["stderr"] == sha(b""),
                "foreign transport",
            )
            if stage == "fit":
                need(
                    result is None and not direct and arrival["children"] == [-9],
                    "excluded session reused",
                )
                continue
            if direct:
                status = row["status"].encode()
                need(arrival["monitor"] == sha(status), "changed monitor")
                worker.validate(status, arrival["returncode"], arrival["children"])
            else:
                need(arrival["children"] == [0], "failed preflight")
            parsed = analysis.gate.parse(data, stage, ranks, proof, direct=direct)
            need(
                all(result[k] == v for k, v in arrival.items())
                and result["ns"] > 0
                and result["start"] == digest(start),
                "broken delivery",
            )
            if direct:
                need(
                    result["rows"] == sha(encode(parsed))
                    and result["cases"] == len(parsed),
                    "changed clocks",
                )
                if stage != "check":
                    verified[stage] = data
            earlier[stage] = digest(result)
    return verified


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    need(
        all(
            sha((Path(__file__).parents[2] / name).read_bytes()) == digest
            for name, digest in OTHER.items()
        ),
        "changed supporting source",
    )

    def parse(name):
        return source.PARSE(raw[name + ".json"])

    parent = parse("lesson212")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and not any(parent[k] for k in p.plan.DENY)
        and parent["trial"] == INPUTS["trial211.json"]
        and parent["max_proposals"] == 0,
        "stale diagnosis",
    )
    build_info = parse("compiler213")
    need(
        sha(plan.source()) == build_info["source"] == build.SOURCE
        and all(
            build.old.hook.native.LIBS[k] == v
            for k, v in build_info["libraries"].items()
        )
        and build_info["headers"] == build.old.hook.INCLUDES,
        "different toolchain",
    )
    for mode in ("native", "checked"):
        obj, exe = build_info["compiler"][mode]
        need(
            obj["digest"] == build.OBJECTS[mode]
            and exe["digest"] == build.IMAGES[mode]
            and 0 < obj["assembly"]["ns"] < obj["ns"]
            and exe["ns"] > 0,
            "invalid image",
        )
    ranks, proof = raw["ranks201.bin"], raw["source201.json"]
    menus = {stage: sha(plan.schedule(ranks, proof, stage)) for stage in plan.STAGES}
    exposure = plan.exposure(ranks, proof)
    need(
        menus == parse("plan213")
        and exposure == parse("exposure213")
        and len(exposure) == 72,
        "changed plan",
    )
    need(
        PINS["clock201.json"] == prior.prior.prior.PINS["clock201.json"],
        "different CPU clock",
    )
    (clock,) = [s["parts"] for s in parse("clock201") if s["n"] == 110]
    need(
        clock["matrix_ns"] == 135276321 and clock["span_ns"] == 618048260,
        "different CPU scope",
    )
    series = validate_series(raw, parse("transport214"), menus)
    model = parse("forecast")
    result = analysis.evaluate(series, model, ranks, proof)
    rows = result.pop("series")
    detail = analysis.reasons(rows)
    need(
        encode(rows) == zlib.decompress(raw["series215.z"])
        and digest(result) == PINS["metrics215.json"]
        and digest(detail) == PINS["reasons215.json"]
        and result["comparisons"] == 216
        and not result["qualifies"]
        and result["training_labels"] == 0,
        "changed comparison",
    )
    return parent, result, detail, model


def verify_archives(raw, profile, files):
    prior.prior.prior.verify_origin(raw, files)
    prior.origin.reader.cov.inventory(profile, raw["reference.json"])


def diagnose(reports):
    parent, result, detail, model = reports
    held = result["held"]
    need(
        held["B"]["cases"] == 18 and held["B"]["robust"] == held["P"]["robust"] == 0,
        "unexpected robustness",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["metrics215.json"],
        "level": "isolated_cpu_ggml_with_archived_ranks_and_constructed_tensors",
        "hypothesis": "four_row_panel_time_improves_consistently_after_pack_and_scatter",
        "observation": "lower_median_but_no_held_case_clears_all_four_triples",
        "source_ranks": INPUTS["ranks201.bin"],
        "held": held,
        "diagnostic_forecast": model,
        "forecast_beats_constant_and_unity": result["predictor_better"],
        "held_by_shape": detail,
        "isolated_only": True,
        "excluded_transport": "00_orphan_sigkill",
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [
            *parent["skip"],
            "infer_stable_expert_time_from_four_row_coverage_or_medians",
        ],
        "unresolved": parent["unresolved"]
        + ["variable_charged_cpu_cost_in_aligned_expert_panels"],
        "metric_deltas": None,
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "separate_cpu_time_drift_from_per_expert_work_without_repeating_the_panel",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "packet216_memory",
        "packet213",
        "packet213_build",
        "packet214",
        "packet214_worker",
        "packet215",
        "origin212_memory",
        "stream169",
        "stream170",
        "stream171",
        "ggml161_build",
        "ggml162",
        "support201",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "origin212_lesson")
        proof = p.plan.record(db, "origin212_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and all(db.read_artifact(proof["id"], k) == raw[k] for k in INPUTS),
            "missing previous study",
        )
        tip = parent
        for key in ("packet216_evidence", "packet216_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "packet216_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "packet216_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["metrics215.json"] and encode(identity) == encode(INPUTS),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["required"],
        "avoid": digest,
        "skip": tip["skip"],
        "forecast_rejected": tip["forecast_rejected"],
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
