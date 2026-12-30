"""One-shot CPU ablations. The pinned host program is the only permitted worker."""

import json
import tempfile
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_bridge_build as build
from . import dream_bridge_inputs as cases
from . import dream_expert_memory as prior
from .dream_match import need

p = prior.p
PINS = {
    "build-first.json": build.FIRST,
    "build-first.log": build.LOG,
    "build-second.json": "132f2f79ca8b62e00f2e48275c27687735c3b19174581263ee13a75c4b47fe31",
    "build-second.log": "df68887319cb6c076c523f68270a7247f24e94a97e76ef1ddadb4322a08f29e9",
    "instrument.json": "e3e8389a2b15e83a5fb6fcbb7bde3a2c65a13a1f3481f7b385c608b6d7372efe",
}
save = prior.study.collect.save


def inspect_build(files):
    need({k: sha(v) for k, v in files.items()} == PINS, "unbound build")
    left, right = [
        json.loads(files["build-" + k + ".json"]) for k in ("first", "second")
    ]
    audit = json.loads(files["instrument.json"])
    before, after = [
        build.resources(files["build-" + k + ".log"]) for k in ("first", "second")
    ]
    changed = {k for k, v in left["kernels"].items() if right["kernels"][k] != v}
    need(
        left["host_source"] == right["host_source"] == audit["host"]
        and left["host"] == right["host"]
        and not left["gpu_executed"]
        and not right["gpu_executed"]
        and set(before) == set(after) == changed,
        "confounded repair",
    )
    ok = all(
        after[k]["stack"] == after[k]["loads"] == after[k]["stores"] == 0
        and before[k]["stack"] > 0
        and after[k]["registers"] <= before[k]["registers"]
        for k in changed
    )
    return {
        "before": before,
        "after": after,
        "stack_removed": ok,
        "controls_unchanged": sorted(set(left["kernels"]) - changed),
        "audit": audit["binary"],
        "device_probe": right["device"] if ok else None,
        "speedup": None,
    }


def parent(db):
    last = p.plan.record(db, "alias_result")
    need(
        last
        and len(last["dependencies"]) == 1
        and last["payload"] == prior.review(db.read_artifact(last["id"], "address.bin"))
        and last["payload"]["proposal"]["target"] == "paired_expert_overlap",
        "missing parent",
    )
    return last["id"]


def plan(files):
    build.old.read("dream_bridge_kernel.cuh", build.KERNEL)
    build.old.read("dream_bridge_runner.cuh", build.RUNNER)
    observation = inspect_build(files)
    raw, waves = cases.views()
    scope = {
        **prior.study.collect.scope(),
        **p.scope("bridge_build", "bridge_inputs", "bridge_collect", "expert_memory"),
        "kernel": build.KERNEL,
        "runner83": build.RUNNER,
    }
    fixed = {
        "parent": prior.CHECK,
        "scope": scope,
        "builds": PINS,
        "packet": sha(raw),
        "overlap": list(cases.OVERLAP),
        "compiler": observation,
        "host_processes": 4,
        "device_processes": 0,
        "expected": {
            key: sha(b"".join(v for _, _, v in cases.frames(waves, i)))
            for i, key in enumerate(cases.ARMS)
        },
        "guard_changes": 0,
        "runtime_prediction": None,
        **p.plan.DENY,
    }
    return fixed, raw, waves


def collect(store, folder, worker):
    files = {k: build.old.prior.artifact(folder / k, v) for k, v in PINS.items()}
    fixed, raw, waves = plan(files)
    exe = build.old.prior.artifact(worker, fixed["compiler"]["audit"])
    target = store / "bridge"
    with p.locked(store) as db:
        last = parent(db)
        need(not p.plan.record(db, "bridge_claim"), "consumed")
        target.mkdir(mode=0o700)
        save(target / "plan.json", encode(fixed) + b"\n")
        p.claim(db, "bridge_claim", fixed["scope"], fixed, [last])
        receipt = []
        for i, k in enumerate(cases.ARMS):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                save(root / "audit", exe)
                (root / "audit").chmod(0o500)
                data = build.run(
                    ["./audit"], root, payload=bytes([i]) + raw, timeout=60
                )
                save(target / (k + ".bin"), data)
                receipt.append(cases.verify(data, waves, i))
                need(sha(data) == fixed["expected"][k], "prediction mismatch")
        save(target / "capture.json", encode(receipt) + b"\n")
    return receipt
