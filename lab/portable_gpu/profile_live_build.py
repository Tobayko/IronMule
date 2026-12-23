"""Cross-build isolated J8 native witnesses after the verified V60 route check.

No device invocation or serving permission. The old panel stays unchanged.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import (
    generation_bundle,
    layout_lab,
    profile_fixed,
    profile_mmq,
    profile_panel,
    profile_trial,
    profile_y_copy,
    profile_y_panel,
)
from . import (
    profile_live_routes as routes,
)
from . import (
    profile_live_y as live,
)

MODE = "live-y"
PARENT = "d2170de8f519e776f1af6d89a28fde2ac3fe6279160cf5e514008b63d450837f"
ROUTES = "bf6cc98c3bfef54d985e417d82bad238c577e3008e3bc57d11887e93cf104b40"
TAGS = {"stock": 0x53544F43, MODE: 0x4C495645}


def _need(condition, reason):
    if not condition:
        raise ValueError(f"invalid J8 witness ({reason})")


def program(mode):
    """Report observed function identity after the existing per-launch output checks."""
    _need(mode in TAGS, "arm")
    symbol = (
        "im_live_mmq<8>"
        if mode == MODE
        else ("mul_mat_q<GGML_TYPE_Q4_K, 8, false, GGML_PREC_Q8, true, false>")
    )
    text = (live.worker() if mode == MODE else profile_fixed.worker()).decode()
    expected = 2 if mode == MODE else 0
    # The live wrapper's existing hook counts successful submissions, once
    # directly and once during graph capture. Graph launches do not call it.
    text = (
        """static unsigned im_submissions;
static unsigned char im_challenge[32];
static unsigned im_case;
#define IRONMULE_FIXED_SUBMITTED() (++im_submissions)
"""
        + text
    )
    text = profile_mmq._once(
        text,
        "        int count;",
        """        require(std::fread(im_challenge, 1, sizeof(im_challenge), stdin) == sizeof(im_challenge));
        int count;""",
    )
    text = profile_mmq._once(
        text, "    auto x = upload(", "    im_submissions = 0;\n    auto x = upload("
    )
    text = profile_mmq._once(
        text,
        "    CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));",
        """    cudaGraphNodeType kind;
    CUDA_CHECK(cudaGraphNodeGetType(node, &kind));
    require(kind == cudaGraphNodeTypeKernel);
    CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));""",
    )
    text = profile_mmq._once(
        text,
        f"    require(params.func == (void *) {symbol});",
        f"""    const uint32_t observed = params.func == (void *) {symbol} ? {TAGS[mode]}u : 0u;
    require(observed != 0 && im_submissions == {expected});""",
    )
    emit = "    emit(direct.data()+guard, outputs*sizeof(float));"
    text = profile_mmq._once(
        text,
        emit,
        emit
        + """
    const uint32_t witness[] = {0x4a385731u, observed, im_case++, im_submissions, 8, repeats};
    emit(witness, sizeof(witness));
    emit(im_challenge, sizeof(im_challenge));""",
    )
    return text.encode()


def _pinned(path, digest, limit=4_000_000):
    data = generation_bundle._read(Path(path), limit)
    _need(sha(data) == digest, "input drift")
    return data


def _compile(headers, path, mode, native_pin, target_pin):
    nvcc, objcopy = shutil.which("nvcc"), shutil.which("objcopy")
    _need(nvcc and objcopy, "compiler tools")
    path.mkdir(mode=0o700, exist_ok=False)
    for name, data in headers.items():
        dest = path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    source = program(mode)
    (path / "panel.cu").write_bytes(source)
    flags = [Path(nvcc).resolve(), *layout_lab.SERVICE_FLAGS, "panel.cu"]
    layout_lab._run([*flags, "--cubin", "-o", "panel.cubin"], path, timeout=120)
    image = _pinned(path / "panel.cubin", native_pin)
    code = live._code(image) if mode == MODE else profile_mmq._code(image, 8)["routed"]
    _need(code == target_pin, "device code")
    # NVCC embeds the PID in two local ELF symbol names. Strip the symbol
    # table before pinning and executing, then check the embedded image.
    layout_lab._run([*flags, "-o", "linked"], path, timeout=120)
    layout_lab._run([Path(objcopy).resolve(), "--strip-all", "linked", mode], path)
    layout_lab._run(
        [
            Path(objcopy).resolve(),
            "-O",
            "binary",
            "--only-section=.nv_fatbin",
            mode,
            "panel.fatbin",
        ],
        path,
    )
    embedded = profile_y_copy._embedded((path / "panel.fatbin").read_bytes(), image)
    return {
        "device_code": code,
        "embedded_cubin": embedded,
        "header": sha(headers[layout_lab.TARGET]),
        "worker": sha(source),
        "binary": sha((path / mode).read_bytes()),
        "graph_tag": TAGS[mode],
    }


def compile_workers(tree, prior, baseline, previous, destination, *, libraries=None):
    """Consume only verified local J8 outputs. Never execute a supplied binary."""
    profile_trial.prefix_sources()
    _pinned(Path(routes.__file__), ROUTES)
    base = json.loads(
        _pinned(Path(baseline) / "compile-only.json", profile_y_panel.BUILD)
    )
    prior = Path(prior)
    caller = json.loads(_pinned(prior / "compile-only.json", PARENT))
    report = json.loads(_pinned(prior / "routes.json", caller["host_check"]))
    raw = _pinned(prior / "routes.i32", report["output"])
    _need(
        routes.audit(raw) == report["shapes"] and caller["header"] == report["header"],
        "route drift",
    )
    headers = layout_lab._headers(Path(tree))
    stock = base["arms"]["stock"]
    _need(
        sha(headers[layout_lab.TARGET]) == stock["header"]
        and sha(profile_fixed.worker()) == stock["worker"],
        "stock drift",
    )
    parent = live.specialize(
        profile_y_copy.specialize(profile_fixed.generate(headers[layout_lab.TARGET]))
    )
    candidate = routes.specialize(parent)
    _need(
        _pinned(prior / layout_lab.TARGET, caller["header"]) == candidate
        and sha(live.worker()) == caller["worker"],
        "candidate drift",
    )
    _pinned(prior / "panel.cubin", caller["native"])
    root = Path(destination).absolute()
    _need(root.resolve() == root, "unsafe destination")
    root.mkdir(mode=0o700, exist_ok=False)
    arms = {
        "stock": _compile(
            headers,
            root / "control",
            "stock",
            stock["embedded_cubin"],
            stock["device_code"],
        )
    }
    headers[layout_lab.TARGET] = candidate
    arms[MODE] = _compile(
        headers, root / "candidate", MODE, caller["native"], caller["device_code"]
    )
    for key, folder in (("stock", "control"), (MODE, "candidate")):
        (root / folder / key).rename(root / key)
    fixtures = base["fixtures"]
    for n in profile_y_panel.ROWS:
        fixture = fixtures[str(n)]
        data = profile_panel.payload(n)
        _need(sha(data) == fixture["input"], "fixture drift")
        host = profile_y_panel._host(Path(previous), n, base)
        profile_panel.numerical(n, host)
        for key in arms:
            result = layout_lab._run(
                [root / key, "--host"], root, payload=data, libraries=libraries
            )
            _need(result == host, "reference drift")
    result = {
        "mode": MODE,
        "parent": PARENT,
        "control": profile_y_panel.BUILD,
        "arms": arms,
        "fixtures": fixtures,
        "host_check": caller["host_check"],
        "device_measurements": 0,
        "serving_authorized": False,
        "g2": False,
    }
    (root / "compile-only.json").write_bytes(encode(result))
    return result
