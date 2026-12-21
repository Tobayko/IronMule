"""Generate a private, exact-row CUDA counterprobe from the original training split.

Exploratory follow-up. The row rule was devised after inspecting the comparison.
The old held-out observations are not validation of the generated program.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path
from statistics import median

import numpy as np

from ironmule import reduce_codegen
from ironmule._experience_store import encode, sha

from . import local_shape_learning as local
from . import synthesis_lab, training_history


def learn(training):
    """Select a challenger by fitted mean, then require support on each training host."""
    model = local.fit(training)
    forecasts = [local._forecast(model, local._relative(rows[0])) for rows in training]
    chosen = int(np.mean(forecasts, axis=(0, 2)).argmin())
    shape = local.SHAPES[chosen]
    support = []
    for study in training:
        ratios = [np.exp(local._relative(grid)[chosen]) for grid in study]
        support.append([float(median(values)) for values in zip(*ratios, strict=True)])
    widths = [w for w, values in zip(local.WIDTHS, zip(*support, strict=True), strict=True)
              if max(values) * 1.02 < 1]
    return {"shape": list(shape), "parent": list(local.INCUMBENT), "widths": widths,
            "model_sha256": sha(encode(model)), "host_medians": support, "training_hosts": len(training),
            "serving_authorized": False, "performance_evidence": False, "scope": "exploratory-probe-only"}


def _unit(shape, widths, *, reference=local.INCUMBENT):
    """Keep the original partial and finish kernels and freeze both launch dimensions per call."""
    if (type(shape) is not list or any(type(v) is not int for v in shape) or tuple(shape) not in local.SHAPES
            or type(widths) is not list or any(type(w) is not int or w not in local.WIDTHS for w in widths)
            or widths != sorted(set(widths))):
        raise ValueError("unrecognized CUDA launch")
    if (type(reference) is not tuple or any(type(v) is not int for v in reference)
            or reference not in local.SHAPES):
        raise ValueError("unrecognized CUDA control")
    stock = reduce_codegen.generate([shape], default=reference)
    # Exclude mutable runtime setters and any serving API. The isolated
    # measurement harness reserves the maximum scratch for every invocation.
    body = stock[:stock.index(b"static thread_local")]
    body += stock[stock.index(b"static bool im_compact_start("):stock.index(b'extern "C"')]
    run = stock[stock.index(b"static bool im_compact_run("):stock.index(b'bool ironmule_reduce_cuda(')]
    run = run[:run.rindex(b'extern "C"')]
    test = " || ".join(f"rows == {w}" for w in widths) or "false"
    helper = f"""static bool im_probe_selected(int rows) {{ return {test}; }}
"""
    launch = f"""    const bool use_probe = im_probe_selected(rows);
    const int im_threads = use_probe ? {shape[0]} : {reference[0]};
    const int im_parts = use_probe ? {shape[1]} : {reference[1]};
"""
    marker = b"    if (!im_compact_start("
    if run.count(marker) != 1 or run.count(b"partial, im_parts, out") != 1:
        raise ValueError("changed CUDA reduction ABI")
    return synthesis_lab._unit(body + helper.encode() + run.replace(marker, launch.encode() + marker))


def generate(training):
    result = learn(training)
    sources = {}
    if result["widths"]:
        sources = {"control": _unit(result["shape"], []), "candidate": _unit(result["shape"], result["widths"])}
    result["sources"] = {name: sha(raw) for name, raw in sources.items()}
    return result, sources


def _compile(sources, compiler, headers=None):
    """Compile and link in an empty directory. Never load a generated library."""
    if not compiler.is_absolute() or compiler.name != "nvcc":
        raise ValueError("absolute path to the CUDA compiler required")
    with tempfile.TemporaryDirectory() as work:
        env = {"HOME": work, "PATH": str(compiler.parent) + os.pathsep + os.defpath,
               "CUDA_VISIBLE_DEVICES": "-1", "TMPDIR": work}
        # Redistributable toolkits can have headers and runtimes at the
        # toolkit root instead of nvcc's default targets/<arch> location.
        toolkit = compiler.resolve().parent.parent
        paths = [flag + str(toolkit / sub) for flag, sub in (("-I", "include"), ("-L", "lib"), ("-L", "lib64"))
                 if (toolkit / sub).is_dir()]
        if headers is not None:
            for directory in (headers / "x86_64-linux-gnu", headers):
                if not directory.is_absolute() or not directory.is_dir():
                    raise ValueError("invalid system header directory")
                paths.extend(["-isystem", str(directory)])
        for name, raw in sources.items():
            source = Path(work) / (name + ".cu")
            source.write_bytes(raw)
            output = source.with_suffix(".so")
            subprocess.run([str(compiler), *paths, "-std=c++17", "-arch=sm_86", "-O3", "--shared", "-Xcompiler", "-fPIC",
                            str(source), "-o", str(output)], cwd=work, env=env, stdin=subprocess.DEVNULL,
                           check=True, timeout=120)
            if output.read_bytes()[:4] != b"\x7fELF":
                raise ValueError("missing linked CUDA unit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--nvcc", type=Path, required=True)
    parser.add_argument("--system-headers", type=Path, help="Optional compatible x86-64 Linux include tree")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with training_history._exclusive(args.store):
        _, rows = training_history._replay(args.root, args.index, args.sha256, args.store, restart=True)
        training, _ = training_history._split(rows)[0]
        proposal, sources = generate(training)
        if sources:
            _compile(sources, args.nvcc, args.system_headers)
        proposal.update(inputs=args.sha256, compiled_target="sm_86" if sources else None, gpu_executed=False)
        args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, raw in sources.items():
            (args.output / (name + ".cu")).write_bytes(raw)
        (args.output / "proposal.json").write_bytes(encode(proposal) + b"\n")
        print(encode(proposal).decode())


if __name__ == "__main__":
    main()
