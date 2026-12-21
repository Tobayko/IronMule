"""Generate and build two isolated SM86 MoE destination-index experiments.

Only pinned CUDA source can enter the compiler. An activity trace selects
a template width. No observed string is inserted into a translation unit.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import struct
import tempfile
import textwrap
from pathlib import Path

from ironmule import expert_layout
from ironmule._experience_store import encode, sha

from . import (
    cuda_check,
    cuda_dream,
    generation_bundle,
    layout_lab,
    layout_oracle,
    paired_35b,
    profile_dream,
    short_oracle,
)

# ggml_type 12 = Q4_K and ggml_prec 30 = Q8 in the pinned source.
_FUSED = re.compile(r"(?:void )?mul_mat_q<\(ggml_type\)12, (8|16), false, \(ggml_prec\)30, true, false>\(")
MODES = ("share-first-k", "direct-writeback")


def select(report):
    """Require the actual fused specialization and its native SM86 block dimensions."""
    plan = report["next_investigation"]
    if not plan or plan["family"] != "MMQ" or not (match := _FUSED.match(plan["symbol"])):
        return None
    for case in plan["support"]:
        for seed in paired_35b.SEEDS:
            phase = report["waves"][f"{seed}-{case}"]["phases"]["prefill"]
            if not phase["unique_leader"] or phase["leader"] != plan["symbol"] or not any(
                    shape["grid"][1:] == [8, 1] and shape["block"] == [32, 8, 1]
                    for shape in phase["leading_shapes"]):
                return None
    return int(match[1]) if plan["support"] else None


def _once(source, anchor, new):
    if source.count(anchor) != 1:
        raise ValueError("ambiguous MMQ specialization")
    return source.replace(anchor, new)


def generate(stock, width, mode):
    """Change only the fused, full-K, mapped Q4_K branch in the pinned MMQ kernel."""
    if sha(stock) != expert_layout.PIN or type(width) is not int or width not in (8, 16) or mode not in MODES:
        raise ValueError("unknown MMQ input or transformation")
    source = stock.decode()
    declaration = "    extern __shared__ int ids_dst_shared[]; // Stored at beginning of shared memory.\n"
    start = source.index(declaration) + len(declaration)
    end = source.index("    // The fused kernel needs", start)
    # The predicate is uniform across a complete block. The ordinary dense
    # path must still populate the identity table and reach its barrier.
    predicate = f"""#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
    constexpr bool im_fused = has_fusion && !fallback && !force_tiling &&
        type == GGML_TYPE_Q4_K && prec_src1 == GGML_PREC_Q8 && J == {width};
    const bool im_routed = im_fused && ids_dst != nullptr;
#else
    constexpr bool im_routed = false;
#endif
"""
    identity = textwrap.indent(source[start:end].rstrip(), "    ")
    source = source[:start] + predicate + "    if (!im_routed) {\n" + identity + "\n    }\n\n" + source[end:]
    start = source.index("#pragma unroll", source.index("// There is no previous tile"))
    end = source.index("        }\n\n        offset_y ", start)
    copy = source[start:end]
    if mode == "direct-writeback":
        # Write-back reads only live indices after its j < tile_y_j_sup
        # check. Preserve the existing shared-memory footprint and offsets.
        copy = "            if (!im_routed) {\n" + textwrap.indent(copy, "    ") + "            }\n"
        boundary = source.index("    // kbc == k block continuous", end)
        replacement = _once(source[end:boundary], "ids_dst_shared, dst + offset_dst, tmp_fixup, y_scale_tile,",
                            "(im_routed ? ids_dst + col_low : ids_dst_shared), dst + offset_dst, tmp_fixup, y_scale_tile,")
        source = source[:end] + replacement + source[boundary:]
    else:
        # The first K iteration synchronizes the whole block before the IDs
        # are read. tile_y starts after the J IDs. Keep the zero-K barrier.
        copy = _once(copy, "            __syncthreads();",
                     "            if (!im_routed || blocks_per_ne00.z == 0) { __syncthreads(); }")
    return (source[:start] + copy + source[end:]).encode()


def _fixture(width, routes):
    worker = layout_lab._service_workers()["stock"]
    if width == 8:
        return short_oracle.workers({"stock": worker})["stock"], short_oracle.cases()
    if routes is None:
        raise ValueError("the long probe needs a routing fixture")
    data = json.loads(generation_bundle._read(routes, 8 << 20))
    if type(data) is not dict or set(data) != {"train", "holdout"} or any(
            type(items) is not list or len(items) != 117 for items in data.values()):
        raise ValueError("unexpected route fixture")
    return worker, layout_oracle.cases(data)[1]


def _code(cubin, width):
    """Compare actual SM86 instructions, not build IDs or host executable sizes."""
    cuda_check._check_cubin(cubin, 86)
    table, = struct.unpack_from("<Q", cubin, 40)
    size, count, string_index = struct.unpack_from("<HHH", cubin, 58)
    if size != 64 or not 0 < string_index < count or table + count * size > len(cubin):
        raise ValueError("invalid CUDA section table")

    def section(i):
        pos = table + size * i
        start, length = struct.unpack_from("<QQ", cubin, pos + 24)
        if not length or start + length > len(cubin):
            raise ValueError("truncated CUDA section")
        return cubin[start:start + length]

    names = section(string_index)
    target = f".text._Z9mul_mat_qIL9ggml_type12ELi{width}ELb0EL9ggml_prec30ELb1ELb0EE".encode()
    code = {}
    for i in range(count):
        offset, = struct.unpack_from("<I", cubin, table + size * i)
        name = names[offset:names.index(b"\0", offset)]
        if name.startswith(b".text."):
            key = "routed" if name.startswith(target) else name.decode("ascii")
            if key in code:
                raise ValueError("duplicate MMQ device symbol")
            code[key] = sha(section(i))
    if "routed" not in code or len(code) < 2:
        raise ValueError("missing MMQ specialization or control")
    return code


def _score(width, periods):
    # Neither transformation changes the launch grid or shared allocation.
    validate = short_oracle._medians if width == 8 else layout_oracle.arm_medians
    gains = []
    for order, period in zip(layout_oracle.ORDERS, periods, strict=True):
        if [item["name"] for item in period] != list(order):
            raise ValueError("unverified device order")
        values = {item["name"]: validate(item["timings"], "A", None, True) for item in period}
        gains.extend(1 - b / min(a, aa) for a, b, aa in zip(values["A"], values["B"], values["AA"], strict=True))
    return min(gains)


def _screen(work, width, tables, builds, hardware):
    parse = short_oracle._parse if width == 8 else layout_oracle.parse
    reference = None
    results = {}
    for mode in MODES:
        periods = []
        for order in layout_oracle.ORDERS:
            period = []
            for name in order:
                key = mode if name == "B" else "stock"
                binary = work / key
                if cuda_dream._hardware() != hardware or sha(binary.read_bytes()) != builds[key]["harness_sha256"]:
                    raise ValueError("device or worker changed")
                raw = layout_lab._run([binary, "--device"], work, payload=tables.tobytes(), device=True)
                timings, blobs = parse(raw, hardware)
                if sha(blobs["host.f32"]) != builds[key]["host_sha256"]:
                    raise ValueError("different numerical fixture")
                if reference is None:
                    if width == 8:
                        short_oracle.check_numerics(blobs, device=True)
                    else:
                        layout_oracle.check_numerics(blobs, layout_oracle.expected(tables), device=True)
                    reference = blobs
                if reference != blobs:
                    raise ValueError("MMQ arithmetic changed")
                period.append({"name": name, "timings": timings, "output_sha256": sha(blobs["device.f32"])})
            periods.append(period)
        results[mode] = {"periods": periods, "worst_gain": _score(width, periods)}
    if cuda_dream._hardware() != hardware:
        raise ValueError("device changed")
    scores = {k: v["worst_gain"] for k, v in results.items()}
    leaders = [k for k, value in scores.items() if value > 0 and value == max(scores.values())]
    return {"hardware": hardware, "results": results, "isolated_pick": leaders[0] if len(leaders) == 1 else None}


def _build(work, headers, width, routes, *, libraries=None, device=False):
    """By default only the scalar reference runs. GPU execution needs explicit opt-in."""
    if type(device) is not bool or type(width) is not int or width not in (8, 16):
        raise ValueError("invalid MMQ build")
    hardware = None
    if device:
        hardware = cuda_dream._hardware()
        if libraries or hardware["cc"] != "8.6" or hardware["gpu"] != "NVIDIA RTX A6000":
            raise ValueError("expected an isolated RTX A6000")
    worker, tables = _fixture(width, routes)
    anchor = "    CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));"
    expected = f"mul_mat_q<GGML_TYPE_Q4_K, {width}, false, GGML_PREC_Q8, true, false>"
    worker = _once(worker.decode(), anchor, anchor + "\n    require(params.func == (void *) " + expected + ");").encode()
    stock = headers[layout_lab.TARGET]
    variants = {mode: generate(stock, width, mode) for mode in MODES}
    compiler = shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("NVCC required for the MMQ experiment")
    for name, body in headers.items():
        path = work / name
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.write_bytes(body)
    (work / layout_lab.WORKER.name).write_bytes(worker)
    flags = [compiler, *layout_lab.SERVICE_FLAGS, layout_lab.WORKER.name]
    version = layout_lab._run([compiler, "--version"], work, timeout=15).decode()
    results, instructions = {}, {}
    reference = None
    for name, header in {"stock": stock, **variants}.items():
        (work / layout_lab.TARGET).write_bytes(header)
        layout_lab._run([*flags, "--cubin", "-o", "mmq.cubin"], work, timeout=120)
        cubin = (work / "mmq.cubin").read_bytes()
        instructions[name] = _code(cubin, width)
        layout_lab._run([*flags, "-o", name], work, timeout=120)
        raw = layout_lab._run([work / name, "--host"], work, payload=tables.tobytes(), libraries=libraries)
        if reference is None:
            reference = raw
            if width == 8:
                short_oracle.check_numerics(short_oracle._parse(raw, None)[1], device=False)
            else:
                layout_oracle.check_numerics(layout_oracle.parse(raw, None)[1],
                                             layout_oracle.expected(tables), device=False)
        elif raw != reference:
            raise ValueError("different host reference")
        results[name] = {"header_sha256": sha(header), "cubin_sha256": sha(cubin),
                         "device_code_sha256": instructions[name].pop("routed"),
                         "harness_sha256": sha((work / name).read_bytes()), "host_sha256": sha(raw)}
    if (len({r["device_code_sha256"] for r in results.values()}) != len(results)
            or any(control != instructions["stock"] for control in instructions.values())):
        raise ValueError("expected only the selected MMQ specialization to change")
    return variants, {"tile": width, "nvcc": version.strip().splitlines()[-1], "arms": results,
                      "fixture_sha256": sha(tables.tobytes()), "host_values_per_arm": len(reference) // 4,
                      "gpu_executed": device, "serving_authorized": False, "performance_evidence": False,
                      "device_screen": _screen(work, width, tables, results, hardware) if device else None}


def prepare(archive, digest, store, tree, output, *, routes=None, libraries=None, device=False):
    report = profile_dream.replay(archive, digest, store, restart=True)
    width = select(report)
    if not width:
        raise ValueError("no repeatable supported fused Q4_K leader")
    headers = layout_lab._headers(tree)
    with tempfile.TemporaryDirectory() as work:
        variants, summary = _build(Path(work), headers, width, routes, libraries=libraries, device=device)
    summary.update(profile_sha256=digest, observation_sha256=sha(encode(report)))
    output.mkdir(mode=0o700, exist_ok=False)
    stock = headers[layout_lab.TARGET].decode().splitlines(True)
    target = "ggml/" + layout_lab.TARGET
    for name, header in variants.items():
        patch = difflib.unified_diff(stock, header.decode().splitlines(True), fromfile="a/" + target, tofile="b/" + target)
        (output / (name + ".patch")).write_text("".join(patch))
    (output / "build.json").write_bytes(encode(summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("digest")
    parser.add_argument("store", type=Path)
    parser.add_argument("tree", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--routes", type=Path)
    parser.add_argument("--device", action="store_true", help="run both variants on one dedicated local A6000")
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.digest, args.store, args.tree, args.output,
                             routes=args.routes, device=args.device)))
