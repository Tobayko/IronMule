"""Build the separate J16 follow-up to the live-Y screen, without launching CUDA."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from ironmule._experience_store import encode, sha

from . import (
    layout_lab,
    layout_oracle,
    profile_mmq,
    profile_pair,
    profile_trial,
    profile_y_copy,
)
from . import profile_pair_panel as pair

TAGS = {"stock": 0x53544F43, pair.MODE: 0x50414952}
# Restore the original timed path for every case by constructing a fresh map.
# This last replay is deliberately outside all 41 event pairs. A rotation
# within each full group of 16 is a bijection even for the final group.
_PROBE = """
    std::vector<int> shuffled = ids;
    for (int j = 0; j < slots; ++j) {
        const int row = ids[j], group = row / 16;
        const int shift = 1 + (im_nonce[group % 32] + im_case) % 15;
        shuffled[j] = group * 16 + (row + shift) % 16;
    }
    CUDA_CHECK(cudaMemcpyAsync(map, shuffled.data(), shuffled.size()*sizeof(int),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(base, 0xff, bytes, stream));
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto probe = read_output(base, shuffled, ref);
    for (int j = 0; j < slots; ++j) {
        require(!std::memcmp(&direct[guard + ids[j]*rows],
                             &probe[guard + shuffled[j]*rows], rows*sizeof(float)));
    }
    const uint32_t witness[] = {0x4a365731u, observed, im_case, im_submissions, 16, repeats};
    emit(witness, sizeof(witness));
    emit(im_nonce, sizeof(im_nonce));
    for (int group = 0; group < 32; ++group) {
        const int row = group * 16 + im_nonce[group] % 16;
        const int col = (im_nonce[(group+1)%32] + im_case * 97) % rows;
        emit(&probe[guard + row*rows + col], sizeof(float));
    }
    ++im_case;"""


def program(mode):
    """Instrument the pinned J16 oracle, retaining the graph and numeric checks."""
    pair.frames.require(mode in TAGS, "unexpected pair arm")
    symbol = (
        "im_fixed_mmq<16>"
        if mode == pair.MODE
        else "mul_mat_q<GGML_TYPE_Q4_K, 16, false, GGML_PREC_Q8, true, false>"
    )
    text = """static unsigned im_submissions;
static unsigned char im_nonce[32];
static unsigned im_case;
#define IRONMULE_FIXED_PAIR_SUBMITTED() (++im_submissions)
""" + profile_pair.worker(mode).decode()
    once = profile_mmq._once
    text = once(
        text,
        "        int count;",
        """        require(std::fread(im_nonce, 1, sizeof(im_nonce), stdin) == sizeof(im_nonce));
        int count;""",
    )
    text = once(
        text, "    auto x = upload(", "    im_submissions = 0;\n    auto x = upload("
    )
    text = once(
        text,
        "    CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));",
        """    cudaGraphNodeType kind;
    CUDA_CHECK(cudaGraphNodeGetType(node, &kind));
    require(kind == cudaGraphNodeTypeKernel);
    CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));""",
    )
    text = once(
        text,
        f"    require(params.func == (void *) {symbol});",
        f"""    const uint32_t observed = params.func == (void *) {symbol} ? {TAGS[mode]}u : 0u;
    require(observed != 0 && im_submissions == {2 if mode == pair.MODE else 0});""",
    )
    emit = "    emit(direct.data()+guard, outputs*sizeof(float));"
    return once(text, emit, emit + _PROBE).encode()


def compile_workers(tree, previous, destination, *, libraries=None):
    """New executables. Recheck the V30 input, the host oracle and both target functions."""
    profile_trial.prefix_sources()
    require = pair.frames.require
    prior, frame = pair._inputs(Path(previous), profile_trial.PAIR_BUILD)
    host = pair._host(Path(previous))
    reference = layout_oracle.expected(
        np.frombuffer(frame, dtype="<i4").reshape(3, 405, 4)
    )
    layout_oracle.check_numerics({"host.f32": host}, reference, device=False)
    headers = layout_lab._headers(Path(tree))
    stock = headers[layout_lab.TARGET]
    root = Path(destination).absolute()
    require(root.resolve() == root, "redirected build")
    nvcc, objcopy = shutil.which("nvcc"), shutil.which("objcopy")
    require(nvcc and objcopy, "compiler tools")
    root.mkdir(mode=0o700, exist_ok=False)
    for name, data in headers.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    run = layout_lab._run
    compiler, tool = Path(nvcc).resolve(), Path(objcopy).resolve()
    flags = [compiler, *layout_lab.SERVICE_FLAGS, layout_lab.WORKER.name]
    version = run([compiler, "--version"], root, timeout=15).decode().splitlines()[-1]
    require(version == prior["nvcc"], "compiler drift")
    controls = {}
    arms = {}
    for key in pair.ARMS:
        header = stock if key == "stock" else profile_pair.generate(stock)
        require(sha(header) == prior["arms"][key]["header"], "header drift")
        source = program(key)
        (root / layout_lab.TARGET).write_bytes(header)
        (root / layout_lab.WORKER.name).write_bytes(source)
        (root / (key + ".cu")).write_bytes(source)
        run([*flags, "--cubin", "-o", key + ".cubin"], root, timeout=160)
        image = (root / (key + ".cubin")).read_bytes()
        sections = profile_mmq._code(image, 16)
        if key == "stock":
            controls = sections
            code = sections["routed"]
        else:
            code = profile_pair._verify(sections, controls)
        require(code == pair.CODES[key], "device code drift")
        run([*flags, "-o", "linked"], root, timeout=160)
        run([tool, "--strip-all", "linked", key], root)
        run(
            [tool, "-O", "binary", "--only-section=.nv_fatbin", key, key + ".fatbin"],
            root,
        )
        native = profile_y_copy._embedded(
            (root / (key + ".fatbin")).read_bytes(), image
        )
        require(
            run(
                [root / key, "--host"],
                root,
                payload=frame,
                libraries=libraries,
                timeout=90,
            )
            == host,
            "changed scalar oracle",
        )
        arms[key] = {
            "header": sha(header),
            "binary": sha((root / key).read_bytes()),
            "graph_tag": TAGS[key],
            "worker": sha(source),
            "embedded_cubin": native,
            "device_code": code,
        }
    (root / "298.bin").write_bytes(frame)
    result = {
        "version": "sm86-j16-probe-v1",
        "parent": profile_trial.PAIR_BUILD,
        "arms": arms,
        "nvcc": version,
        "fixtures": prior["fixtures"],
        "device_measurements": 0,
        "serving_authorized": False,
        "g2": False,
    }
    (root / "compile-only.json").write_bytes(encode(result))
    return result
