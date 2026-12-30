"""One fixed host-only correctness check. No driver, device worker or timing."""

import json
import os

from ironmule._experience_store import encode, sha

from . import dream_expert_build as build
from . import dream_expert_inputs as cases
from .dream_match import need

p = build.prior.p
cuda = build.cuda
PARENT = "1601d631b10317fb7690948f5afa0a8632077fc6b125c3c42f2341df4b9450e6"
BINARY_SET = "ffd60e89982e487d8af937231cd05a9d828f98022d4ca652793d016aa118de03"


def scope():
    return {
        **p.scope(
            "expert_build",
            "expert_shape",
            "expert_inputs",
            "expert_collect",
            "match_cuda",
            "match_host",
            "match_lesson",
            "match_gpu",
        ),
        "host": sha(build.read("dream_expert_host.cpp", build.HARNESS)),
        "runner": sha(build.read("dream_expert_runner.cuh", build.RUNNER)),
        "toolchain_worker": sha((p.ROOT / "layout_lab.py").read_bytes()),
    }


def design(manifest):
    need(
        sha(encode(manifest) + b"\n") == BINARY_SET
        and manifest["device_executed"] is False,
        "unrecognized offline build",
    )
    folds = {}
    for mode in cases.MODES:
        raw, _, bound = cases.inputs(mode)
        folds[mode] = {
            "sha256": sha(raw),
            "bytes": len(raw),
            "absolute_bound": bound,
            "strides": cases.layout(mode),
        }
    return {
        "parent": PARENT,
        "build": BINARY_SET,
        "cases": folds,
        "projections": list(cases.OUTS),
        "arms": list(cuda.ARMS),
        "routes": {k: cases.routes(k) for k in cases.ROUTES},
        "prediction": {
            "same_bits": ["none", "half", "all"],
            "changed_token_1": "rotated",
            "guard_changes": 0,
            "device_speed": None,
        },
        "cpu_calls": 8,
        "gpu_calls": 0,
        "seconds_per_worker": 40,
        "model_inference": False,
        "scope": scope(),
        **p.plan.DENY,
    }


def parent(db):
    last = p.plan.record(db, "match_lesson")
    need(
        last
        and len(last["dependencies"]) == 2
        and sha(encode(last["payload"])) == PARENT
        and last["payload"]["proposal"]["target"] == "q4_moe_dual_decode"
        and last["payload"]["proposal"]["execute"] is False,
        "missing parent lesson",
    )
    return last["id"]


def save(path, packet):
    with path.open("xb") as f:
        f.write(packet)
        f.flush()
        os.fsync(f.fileno())


def collect(store, path, metadata, profile, prior):
    raw = build.prior.artifact(path / "manifest.json", BINARY_SET)
    manifest = json.loads(raw)
    # The same archived geometry is checked independently of the synthetic operands.
    header = build.shape.inspect(build.shape.prefix(metadata))
    routes = build.shape.inspect_routes(profile)
    units = build.prior.verify_build(prior)
    for arm in cuda.ARMS:
        need(
            manifest["arms"][arm]["text"] == units["units"][arm]["text"],
            "different kernel",
        )
    with p.locked(store) as db:
        dep = parent(db)
        need(not p.plan.record(db, "expert_claim"), "consumed")
        fixed = design(manifest)
        target = store / "expert"
        target.mkdir(mode=0o700)
        p.claim(db, "expert_claim", scope(), fixed, [dep])
        save(target / "plan.json", encode(fixed) + b"\n")
        receipt = {
            "plan": sha(encode(fixed)),
            "header": header,
            "routes": routes,
            "calls": [],
        }
        for mode in cases.MODES:
            packet, ref, _ = cases.inputs(mode)
            need(sha(packet) == fixed["cases"][mode]["sha256"], "fixture drift")
            control = None
            for arm in cuda.ARMS:
                need(len(receipt["calls"]) < fixed["cpu_calls"], "budget exhausted")
                actual = build.host_frames(path, manifest, arm, packet)
                save(target / f"{mode}-{arm}.bin", actual)
                metrics = cases.parse(actual, mode, ref)
                if arm == "base":
                    control = actual
                need(actual == control, "host differs from stock")
                receipt["calls"].append({"layout": mode, "arm": arm, **metrics})
        need(
            fixed["scope"] == scope() and len(receipt["calls"]) == 8, "incomplete trial"
        )
        save(target / "receipt.json", encode(receipt) + b"\n")
    return receipt
