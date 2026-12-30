"""Reproduce the two offline validations. Admit a diagnostic only on its own graph."""

import argparse
import json
from pathlib import Path
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_expert_collect as collect
from . import dream_expert_transfer as transfer
from . import epyc_parent
from .dream_match import need

model = transfer.model
p, cases, build = collect.p, collect.cases, collect.build
PINS = {
    "capture.json": "c817c1cf153e25940114179e598959bba9dc243b99149f8b223debfa1b26e907",
    "build.json": collect.BINARY_SET,
    "compact.bin": "b78bb41554489baa7f5f7b6509b4e5efa2cc51ef994d36b8153d3ffe1fc7ce57",
    "padded.bin": "2e1276a80a6d471bd8d9f40f3f73f659ecff928906a4f57b2cdeaa02d0269212",
}


def _current_scope(fixed):
    current = collect.scope()
    need(current == fixed["scope"], "archived host study cannot qualify current runtime")
    return current


def sealed():
    return {
        k: build.prior.artifact(
            p.ROOT
            / "results"
            / ("epyc-expert-" + Path(k).stem + "-20261226" + Path(k).suffix),
            v,
        )
        for k, v in PINS.items()
    }


def host(data):
    need({k: sha(v) for k, v in data.items()} == PINS, "host evidence")
    manifest = json.loads(data["build.json"])
    fixed = collect.design(manifest)
    receipt = json.loads(data["capture.json"])
    if receipt["plan"] != sha(encode(fixed)):
        fixed = {**fixed, "scope": epyc_parent.scope(fixed["scope"])}
    need(receipt["plan"] == sha(encode(fixed)), "changed experimental design")
    records = []
    for mode in cases.MODES:
        _, ref, _ = cases.inputs(mode)
        outputs = cases.parse(data[mode + ".bin"], mode, ref)
        for arm in collect.cuda.ARMS:
            records.append({"layout": mode, "arm": arm, **outputs})
    need(encode(receipt["calls"]) == encode(records), "worker proof")
    return fixed, {
        "pins": PINS,
        "cpu_processes": len(records),
        "device_processes": 0,
        "output_floats": sum(v["values"] for v in records),
        "guard_floats": sum(v["guards"] for v in records),
        "header": receipt["header"],
        "routes": receipt["routes"],
        "expected_route_change_detected": True,
        "exact_host_variants": True,
        "model_weights_used": False,
    }


def learned(samples, device, other):
    # Refit for diagnostics after scoring. Never evaluate this combined
    # estimate as held out. Abstain outside the shared training support.
    if not (device["exceeds_all_controls"] and other["all_contrasts"]):
        return None
    blocks = [row for rounds in samples.values() for row in rounds]
    sig = {r["signature"] for r in blocks}
    need(len(sig) == 1 and len(blocks) == 4, "diagnostic scope")
    support = [max(min(b["q4"]) for b in blocks), min(max(b["q4"]) for b in blocks)]
    fits = [model.line(b["q4"], b["q5"]) for b in blocks]
    need(all(x > 0 for x, _ in fits) and support[0] < support[1], "no common support")
    return {
        "graph": sig.pop(),
        "source": model.gpu.archive.CAPTURE,
        "q4_support_ns": support,
        "lines": [[float(a), float(b)] for a, b in fits],
        "kind": "diagnostic_only",
        "unit": "ns",
        "ranking": False,
    }


def predict(calibration, graph, source, gap_ns):
    if (
        calibration is None
        or graph != calibration["graph"]
        or source != calibration["source"]
        or type(gap_ns) is not int
        or not calibration["q4_support_ns"][0]
        <= gap_ns
        <= calibration["q4_support_ns"][1]
    ):
        return None
    estimates = [gap_ns * m + b for m, b in calibration["lines"]]
    return {
        "q5_ns": median(estimates),
        "model_range_ns": [min(estimates), max(estimates)],
        "predicts_speedup": False,
    }


def diagnose(samples, extra):
    device = model.evaluate(samples)
    other = transfer.audit(samples, extra)
    calibration = learned(samples, device, other)
    # Strong association is a reason to compare the two projections;
    # neither timings nor identical test values reveal actual expert IDs.
    proposal = None
    if calibration:
        proposal = {
            "target": "paired_expert_overlap",
            "additional_projection": "q5_down",
            "keep_q4_control": True,
            "require_bound_route_ids": True,
            "route_intersections": [0, 4, 8],
            "change": "physical_expert_ids",
            "preserve": ["input_bits", "weight_bits", "output_bits"],
            "max_plans": 1,
            "allow_payment": False,
            "execute": False,
        }
    decision = {
        "calibration": calibration,
        "proposal": proposal,
        "strict_held_seed": device["exceeds_all_controls"],
        "transfer": other["all_contrasts"],
        "fresh_device": False,
        "ids_measured": False,
        "causal": False,
        "gpu_correctness": False,
        "estimated_speedup": None,
        **p.plan.DENY,
    }
    files = {
        k + ".json": encode(v) + b"\n"
        for k, v in (
            ("gaps", samples),
            ("forecast", device),
            ("extra", extra),
            ("transfer", other),
        )
    }
    return {**decision, "checksums": {k: sha(v) for k, v in files.items()}}, files


def analyze(profile, prior, metadata=None):
    raw = sealed()
    fixed, evidence = host(raw)
    if metadata is not None:
        need(
            build.shape.inspect(build.shape.prefix(metadata)) == evidence["header"],
            "model change",
        )
    need(build.shape.inspect_routes(profile) == evidence["routes"], "profile change")
    gpu = build.prior.verify_build(prior)
    for k, item in json.loads(raw["build.json"])["arms"].items():
        need(gpu["units"][k]["text"] == item["text"], "unmatched compiled kernel")
    report, files = diagnose(model.table(profile), transfer.contrast(profile))
    return fixed, evidence, report, files


def remember(store, profile, prior, *, restore=False, metadata=None):
    with p.locked(store) as db:
        parent = collect.parent(db)
        need(restore or p.plan.record(db, "expert_claim"), "no host claim")
        fixed, evidence, report, files = analyze(profile, prior, metadata)
        code = p.scope("expert_study", "expert_forecast", "expert_transfer")
        claim = p.plan.save(db, "expert_claim", _current_scope(fixed), fixed, [parent])
        trial = p.plan.save(db, "expert_evidence", code, evidence, [claim], sealed())
        p.plan.save(db, "expert_decision", code, report, [trial], files)
    return evidence, report, files


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profile", type=Path)
    cli.add_argument("--v81", type=Path)
    args = cli.parse_args()
    need((args.profile is None) == (args.v81 is None), "incomplete archive")
    if args.profile is not None:
        _, proof, summary, _ = analyze(args.profile, args.v81)
        print(encode({"evidence": proof, "decision": summary}).decode())
    else:
        print(encode(host(sealed())[1]).decode())
