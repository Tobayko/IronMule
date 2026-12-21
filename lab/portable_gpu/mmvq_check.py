"""Exercise the original, incumbent and nominated frozen MMVQ images before serving trials."""
from __future__ import annotations

import base64
import os
import re
import shutil
import tempfile
from pathlib import Path

from ironmule import layout_policy, moe_codegen, wave_policy
from ironmule._experience_store import DIGEST, encode, sha

from . import cuda_dream, generation_build, layout_lab, mmvq_oracle

VERSION = "frozen-mmvq-v2"
SOURCE = Path(__file__).with_name("mmvq_oracle.cu")
PIN = "758bb39abd14f5d389acce1113f686ccd674cc988a277fb469eee5f743e0066e"
FLAGS = (*layout_lab.SERVICE_FLAGS, "--cudart", "shared", "-lggml-cuda", "-lggml-base",
         "-ldl", "-Xlinker", "--allow-shlib-undefined")


def required(scope):
    runtime = scope["runtime"]
    plan = scope.get("strategy") or {}
    mapped = any(mode in plan for mode in ("stripe_map", "bins", "cohort", "join", "odd_triple"))
    if "odd_triple" in plan or "odd_dispatch" in runtime or "odd_advice" in runtime:
        wave_policy.odd_enabled(scope, plan)
    if "mmvq_oracle" not in runtime:
        if mapped:
            raise ValueError("column map requires isolated MMVQ verification")
        return False
    if runtime["mmvq_oracle"] != VERSION:
        raise ValueError("unknown MMVQ verification protocol")
    if mapped:
        moe_codegen._plan(plan)
        if "join" in plan:
            wave_policy.stagger_enabled(scope, plan)
        if ("bins" in plan or 16 in plan.get("stripe_map", ())) and runtime.get("load_dispatch") != "load-aware-v1":
            raise ValueError("unbound MMVQ load dispatch")
        if "cohort" in plan and (runtime.get("stagger_dispatch") != "observed-split-v1"
                                  or type(runtime.get("stagger_prefix")) is not int
                                  or runtime["stagger_prefix"] != plan["cohort"]):
            raise ValueError("unbound MMVQ stagger dispatch")
    return "layout" in plan


def _arms(scope, parent, origin):
    return (("original", origin, None), ("incumbent", parent["binary"], parent.get("strategy")),
            ("candidate", scope["binary"], scope["strategy"]))


def _inputs(scope, parent, origin):
    layout_policy.native(origin)
    layout_policy.native(parent["binary"])
    layout_policy.native(scope["binary"])
    if (scope["binary"]["libggml-cuda.so"] == parent["binary"]["libggml-cuda.so"]
            or scope["hardware"]["cc"] != "8.6"):
        raise ValueError("unexpected MMVQ device or unchanged candidate")
    return {"protocol": VERSION, "scope": sha(encode(scope)), "champion": sha(encode(parent)),
            "original": origin, "worker": PIN, "headers": layout_lab.HEADERS, "flags": list(FLAGS),
            "reference": sha(b"".join(mmvq_oracle.expected()))}


def _report(scope, parent, origin, build, device, values):
    if (type(build) is not dict or set(build) != {"nvcc", "binary"}
            or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", build["nvcc"]) or not DIGEST.fullmatch(build["binary"])):
        raise ValueError("invalid MMVQ build")
    mmvq_oracle.validate(values)
    arms = [{"role": role, "image": sha(encode(libs)), "frames": mmvq_oracle.frames(plan, device),
             "values_sha256": sha(values)} for role, libs, plan in _arms(scope, parent, origin)]
    # A single copy suffices only because all three outputs and graph replays must agree bit for bit.
    return {"inputs": _inputs(scope, parent, origin), "build": build, "device": device, "arms": arms,
            "values": base64.b64encode(values).decode("ascii"), "serving_authorized": False}


def check_receipt(archive):
    scope = archive["scope"]
    if required(scope) != ("mmvq_test" in archive):
        raise ValueError("missing or unexpected isolated MMVQ check")
    if "mmvq_test" not in archive:
        return
    receipt = archive["mmvq_test"]
    encoded = receipt["values"]
    if type(encoded) is not str or len(encoded) != 4*((mmvq_oracle.VALUES*4 + 2)//3):
        raise ValueError("invalid MMVQ evidence length")
    expected = _report(scope, archive["champion"], receipt["inputs"]["original"], receipt["build"], True,
                       base64.b64decode(encoded, validate=True))
    if encode(receipt) != encode(expected):
        raise ValueError("MMVQ verification differs from nominated trial")


def bind_original(archive, origin):
    if "mmvq_test" in archive and encode(archive["mmvq_test"]["inputs"]["original"]) != encode(origin):
        raise ValueError("MMVQ original differs from first local calibration")


def _build(root, tree, directory):
    source = SOURCE.read_bytes()
    if sha(source) != PIN:
        raise ValueError("unexpected MMVQ worker source")
    compiler = shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("MMVQ check requires NVCC")
    compiler = Path(compiler).resolve()
    for name, data in layout_lab._headers(tree).items():
        target = root/name
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        target.write_bytes(data)
    (root/SOURCE.name).write_bytes(source)
    version = layout_lab._run([compiler, "--version"], root, timeout=15).decode()
    match = re.search(r"release [0-9.]+, V([0-9.]+)", version)
    if not match:
        raise ValueError("unknown CUDA compiler")
    layout_lab._run([compiler, SOURCE.name, "-L"+str(directory), *FLAGS, "-o", "probe"], root, timeout=120)
    return {"nvcc": match[1], "binary": sha((root/"probe").read_bytes())}


def experiment(tree, state, scope, parent, origin, *, device=False, host_libraries=None):
    """Host mode verifies CPU arithmetic and linkage only. Never admit its receipt."""
    if type(device) is not bool or device and host_libraries is not None:
        raise ValueError("invalid MMVQ loader configuration")
    _inputs(scope, parent, origin)
    if device and cuda_dream._hardware() != scope["hardware"]:
        raise ValueError("changed MMVQ hardware")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        reference = build = None
        observed = []
        for role, libs, plan in _arms(scope, parent, origin):
            frozen = generation_build._destination(state, libs)
            directory = generation_build._verified(frozen, libs)
            identity = scope if role == "candidate" else parent
            opts = {"width8": True} if plan and "width8" in identity["runtime"] else {}
            generation_build.strategy_exports(frozen, plan, (plan or {}).get("layout"), **opts)
            if build is None:
                build = _build(root, tree, directory)
            if sha((root/"probe").read_bytes()) != build["binary"]:
                raise ValueError("MMVQ probe binary changed")
            libraries = str(directory) + (os.pathsep + host_libraries if host_libraries else "")
            raw = layout_lab._run([root/"probe", "--device" if device else "--host", directory],
                                  root, device=device, libraries=libraries)
            generation_build._verified(frozen, libs)
            if device and cuda_dream._hardware() != scope["hardware"]:
                raise ValueError("changed MMVQ hardware")
            frames, values = mmvq_oracle.parse(raw, plan, device)
            observed.append({"role": role, "image": sha(encode(libs)), "frames": frames, "values_sha256": sha(values)})
            if reference is not None and reference != values:
                raise ValueError("different MMVQ output bits across frozen builds")
            reference = values
    receipt = _report(scope, parent, origin, build, device, reference)
    if encode(observed) != encode(receipt["arms"]):
        raise ValueError("inconsistent MMVQ worker observations")
    receipt["arms"] = observed
    return receipt
