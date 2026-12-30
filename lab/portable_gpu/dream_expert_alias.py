"""One address countercheck. Break cloned expert identities while keeping routes fixed."""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from ironmule._experience_store import encode, sha

from . import dream_expert_study as study
from .dream_match import need

p, build, cases = study.p, study.build, study.cases
PARENT = "9f6a6b72cef3420f8ad5ad0eb33cc4ceeecb79dd40b56aef6bad3ee109b6b9ce"


def expected():
    # For every high address, oracle column i now uses logical expert
    # (i+1)%8. The previous low-ID rotation already exercised these
    # weights at this exact token and activation channel.
    original = study.sealed()["padded.bin"]
    _, reference, _ = cases.inputs("padded")
    cases.parse(original, "padded", reference)
    l = cases.layout("padded")
    a = np.frombuffer(original, dtype="<f4").reshape(4, 3, -1)
    target = a.copy()
    for pos, k in enumerate(cases.ROUTES):
        for slot, expert in enumerate(cases.routes(k)[1]):
            if expert >= 128:
                start = cases.GUARD + l["dcol"] + slot * l["dst"]
                sl = slice(start, start + cases.ROWS)
                need(
                    np.all(np.any(a[pos, :, sl] != a[3, :, sl], axis=-1)),
                    "insensitive high ID",
                )
                target[pos, :, sl] = a[3, :, sl]
    need(
        target[0].tobytes() == a[3].tobytes()
        and target[2:].tobytes() == a[2:].tobytes()
        and target[1].tobytes() != a[1].tobytes(),
        "probe coverage",
    )
    return target.tobytes()


def plan(db):
    last = p.plan.record(db, "expert_decision")
    need(last and sha(encode(last["payload"])) == PARENT, "missing linked diagnosis")
    fixed = {
        "parent": PARENT,
        "mode": "padded",
        "replace": "upper_weights_with_next",
        "expected": sha(expected()),
        "arms": list(build.cuda.ARMS),
        "max_workers": 4,
        "gpu": False,
        **p.plan.DENY,
    }
    scope = p.scope("expert_alias", "expert_build", "expert_inputs", "expert_study")
    return last["id"], scope, fixed


def source(stock, headers, arm):
    unit = build.cuda.generate(stock, headers["src/ggml-cuda/vecdotq.cuh"], arm)
    runner = build.read("dream_expert_runner.cuh", build.RUNNER)
    cpu = build.transcribe(unit.decode(), headers) + b"\n#define IM_DEVICE 0\n" + runner
    need(
        sha(cpu) == json.loads(study.sealed()["build.json"])["arms"][arm]["host"],
        "different host kernel",
    )
    # Upper slot j receives logical row j+1. Both weights and bias use the
    # identical permutation. The inputs, ID map and candidate remain unchanged.
    for field in ("x", "dst"):
        prior = f"p+17*8*l.{field}".encode()
        need(cpu.count(prior) == 1, "upper copy")
        cpu = cpu.replace(prior, f"p+17*(i==0?15:7)*l.{field}".encode())
    return cpu


def run(store, tree):
    stock, headers = build.trusted(tree)
    compiler = shutil.which("g++")
    need(compiler, "missing C++")
    packet = cases.inputs("padded")[0]
    with p.locked(store) as db:
        last, scope, fixed = plan(db)
        target = store / "alias"
        need(not p.plan.record(db, "alias_claim"), "consumed")
        target.mkdir(mode=0o700)
        p.claim(db, "alias_claim", scope, fixed, [last])
        receipt = {}
        for arm in fixed["arms"]:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                unit = source(stock, headers, arm)
                (root / "alias.cpp").write_bytes(unit)
                build.run(
                    [compiler, *build.FLAGS, "alias.cpp", "-o", "check"],
                    root,
                    timeout=90,
                )
                data = build.run(["./check"], root, payload=packet, timeout=40)
                study.collect.save(target / (arm + ".bin"), data)
                need(sha(data) == fixed["expected"], "unresolved upper alias")
                receipt[arm] = {"source": sha(unit), "result": sha(data)}
        study.collect.save(target / "receipt.json", encode(receipt) + b"\n")
    return receipt
