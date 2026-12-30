"""Generate a private Q5_K dispatch ablation from an audited SM86 profile."""

import shutil
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import layout_lab as lab
from .dream_match import need

PIN = "eb43a3d506bc6a90cd33357c27b493ef704308fe082c4948ed940ca7f8c29c89"
UNIT = "src/ggml-cuda/template-instances/mmq-instance-q5_k.cu"
SOURCE = "c98bbe1dd91e03362f4136357c6f4e4e2c5328902fdc6fd857d0f608386ffb2e"
COMPILER = "0ba601cfb8eb40cb700eee4bd78fdb7471e62ba3486bed56f9d05ddeaaa3842a"
PROFILE = "f549270461a6ed35e81bc545b66f2be79764fa6fe602dc7cfdb7eb6d2e041738"
ARMS = ("stock", "j8", "j16", "both")
TARGETS = {26: 8, 55: 8, 298: 16}


def geometry(n):
    need(type(n) is int and n in TARGETS, "unsupported prefill")
    j = TARGETS[n]
    slots = 8 * n
    columns = 256 + slots // j
    blocks = columns * 16
    efficiency = 100 * blocks // (84 * ((blocks + 83) // 84))
    need(slots % j == 0 and efficiency >= 90, "partial or split tiles")
    return j, columns, blocks, efficiency


def design(profile):
    need(sha(encode(profile) + b"\n") == PROFILE, "unverified profile")
    design = {}
    for n in TARGETS:
        j, columns, blocks, eff = geometry(n)
        matched = [v for v in profile["populations"] if v["rows"] == n]
        total = profile["totals"][str(n)]
        need(
            {v["panel"] for v in matched} == {0, 1}
            and all(
                v["tile"] == j
                and v["grid"] == [blocks, 1, 1]
                and v["block"] == [32, 8, 1]
                and v["launches"] == 39 * v["calls"]
                for v in matched
            )
            and sum(v["q5_ns"] for v in matched) == total["q5_ns"]
            and 10 * total["q5_ns"] > total["kernel_ns"],
            "unsupported geometry",
        )
        design[n] = (j, columns, eff)
    return design


def condition(profile, arm):
    need(arm in ARMS, "unknown ablation")
    options = []
    for n, (j, columns, eff) in design(profile).items():
        if arm in ("both", f"j{j}"):
            options.append(
                f"(J == {j} && args.ncols_dst == {8 * n} && args.ntj == {columns} && tiles_efficiency_percent == {eff})"
            )
    return " ||\n            ".join(options) or "false"


def guard(profile, arm):
    return (
        """(type == GGML_TYPE_Q5_K && args.type_x == type && !fallback && !has_fusion &&
        prec_src1 == GGML_PREC_Q8 && cc == 860 && nsm == 84 && warp_size == 32 &&
        config.stream_k && config.I == 128 && config.J == J && config.K_vram == 256 &&
        config.nthreads == 256 && nti == 16 && ntzw == 1 && k_chunks == 2 &&
        args.ncols_dst > 0 && args.ncols_dst <= 2384 && args.ntj > 0 && args.ntj <= 405 &&
        args.J_best == J && args.ids_dst && args.tile_spec && args.x && args.y &&
        args.dst && !args.y_scale && !args.fusion.gate && !args.fusion.x_scale &&
        !args.fusion.gate_scale && args.ncols_x == 512 && args.nrows_x == 2048 &&
        args.nrows_dst == 2048 && args.ncols_y == args.ncols_dst &&
        args.nchannels_x == 256 && args.nchannels_y == 1 &&
        args.nsamples_x == 1 && args.nsamples_y == 1 &&
        args.stride_row_x == 2 && args.stride_channel_x == 4096 &&
        args.stride_sample_x == 1048576 && args.stride_channel_y == 1152 &&
        args.stride_sample_y == args.ncols_dst * 144 &&
        args.stride_channel_dst == 16384 && args.stride_sample_dst == args.ncols_dst * 2048 &&
        tiles_efficiency_percent >= 90 && ntiles_dst == args.ntj * 16 &&
        ("""
        + condition(profile, arm)
        + "))"
    )


def generate(raw, profile, arm):
    need(sha(raw) == PIN, "changed CUDA header")
    old = "    if (force_tiling) {"
    predicate = guard(profile, arm)
    need(raw.count(old.encode()) == 1, "dispatch anchor")
    if arm == "stock":
        return raw
    return raw.replace(
        old.encode(),
        (
            "    const bool im101_direct = "
            + predicate
            + ";\n    if (force_tiling || im101_direct) {"
        ).encode(),
    )


def compile_units(tree, folder, profile):
    """Compile the real Q5_K template unit. No driver loading or installation."""
    compiler = Path(shutil.which("nvcc")).resolve()
    need(sha(compiler.read_bytes()) == COMPILER, "unknown CUDA compiler")
    folder = folder.absolute()
    need(
        folder.resolve() == folder and not folder.is_relative_to(tree.resolve()),
        "unsafe build root",
    )
    headers = lab._headers(tree)
    unit = (tree / "ggml" / UNIT).read_bytes()
    need(sha(unit) == SOURCE, "unexpected Q5 instance")
    folder.mkdir(mode=0o700)
    for k, data in {**headers, UNIT: unit}.items():
        dest = folder / k
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    for arm in ARMS:
        header = generate(headers[lab.TARGET], profile, arm)
        (folder / lab.TARGET).write_bytes(header)
        print("compile", arm, sha(header), flush=True)
        flags = [compiler, *lab.SERVICE_FLAGS, UNIT]
        for kind, option in (("o", "-c"), ("cubin", "--cubin")):
            lab._run([*flags, option, "-o", arm + "." + kind], folder, timeout=240)
