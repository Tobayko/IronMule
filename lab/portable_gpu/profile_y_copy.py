"""Generate one isolated SM86 J8 experiment from a verified Dream veto.

This is an offline build. No HTTP, device execution, GPU timing or admission.
The pinned worker retains all grids, controls, poisoning, warmups and checks.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import (
    layout_lab,
    profile_feedback,
    profile_fixed,
    profile_mmq,
    profile_panel,
    profile_trial,
)

PARENT = "bb23b9cf210dd26aca2c8e03518feacb16be0ffba6dd458aa5dae24d845b4263"
MODE = "bounded-y"
SYMBOL = profile_fixed.SYMBOL.replace("12im_fixed_mmq", "14im_bounded_mmq")
STOCK = "8df0ba255416529d16f6906c0e8a180d993dbae31cdc6b85275f9c53e886d617"
PREVIOUS = "23403a1bb4b22225ab14bfe83b08a57ea6d3328f20ab1d90187077e785d1ca43"
ALLOCATOR = "eea6ee27bbab8d2fe85f6738231127519e72985f93c0c5a3be914e7b14ecef25"
_CUDA_STUB = "8302d317358309652e6b8017ab72ed5735e056acd03c2b495d7ca54190ced81e"
_COPY = "                tile_y[l] = by0[l];"
_PRIVATE = "im_process_bounded_y"
_GUARD = """
    static_assert(type == GGML_TYPE_Q4_K && J == 8 && !fallback && !fixup &&
                  prec_src1 == GGML_PREC_Q8 && has_fusion, "unexpected MMQ path");
    static_assert(ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, prec_src1) == 16 &&
                  warp_size == 32 && nwarps == 8 && MMQ_TILE_NE_K == 32 && QI8_1 == 8 &&
                  MMQ_TILE_Y_K == 36 && sz == 36, "unsupported Y tile");
"""


def _need(value, message):
    if not value:
        raise ValueError(message)


def footprint():
    """Enumerate all Y words addressed by load_generic and the half2 scale loads."""
    data = set()
    scales = set()
    for lane in range(32):
        for slot in (0, 1):
            # tile<8,8,int> for B and tile<16,8,int> for the output.
            data_col = lane // 4
            data_k = 4 * slot + lane % 4
            scale_col = 2 * (lane % 4) + slot
            for k in range(0, 32, 8):
                data.add(data_col * 36 + 4 + k + data_k)
                scales.add(scale_col * 36 + k // 8)
    _need(
        data.isdisjoint(scales) and data | scales == set(range(288)),
        "unexpected Y consumer",
    )
    return {
        "data_words": len(data),
        "scale_words": len(scales),
        "highest_index": max(data | scales),
        "previous_words": 512,
        "retained_words": 288,
        "x_word_offset": 520,
    }


def _padding(tree):
    """Cover the last expert even when only one of eight columns is live."""
    src = Path(tree) / "ggml/src/ggml-cuda/mmq.cu"
    _need(
        not src.is_symlink()
        and src.is_file()
        and src.stat().st_size < 1_000_000
        and sha(src.read_bytes()) == ALLOCATOR,
        "unrecognized routed allocator",
    )
    # Pinned routed mmq.cu uses the selected thread count to round up one
    # whole tile. Evaluate the actual 256-thread path, not worker overpadding.
    chunk = 256 * 4
    allocated = ((8 * 144 + chunk - 1) // chunk) * chunk
    largest = 0
    for rows in profile_feedback.ROWS:
        slots = rows * 8
        used = slots * 16 * 144
        for live in range(1, 9):
            end = ((16 - 1) * slots + slots - live + 8) * 144
            _need(end <= used + allocated, "unsafe final Y tile")
            largest = max(largest, end - used)
    return {
        "allocator": ALLOCATOR,
        "available_bytes": allocated,
        "required_bytes": largest,
    }


def _embedded(data, cubin):
    """Check the native SM86 record in nvcc 12.8's actual .nv_fatbin.

    Only this build's stub, one uncompressed native image and its PTX
    fallback are accepted. This does not attest execution or PTX JIT.
    """
    _need(len(data) >= 1112 + len(cubin) and sha(data[:952]) == _CUDA_STUB, "CUDA stub")
    _need(
        struct.unpack_from("<IHHQ", data, 952) == (0xBA55ED50, 1, 16, len(data) - 968)
        and struct.unpack_from("<HHIQ", data, 968) == (2, 257, 64, len(cubin))
        and struct.unpack_from("<I", data, 996)[0] == 86,
        "unknown SM86 container",
    )
    end = 1032 + len(cubin)
    _need(
        cubin
        and data[1032:end] == cubin
        and data.count(cubin) == 1
        and len(data) > end + 80
        and struct.unpack_from("<HHIQ", data, end) == (1, 257, 80, len(data) - end - 80)
        and struct.unpack_from("<I", data, end + 28)[0] == 86,
        "embedded CUDA image mismatch",
    )
    return sha(cubin)


def specialize(parent):
    """Clone exactly one helper. The generic helper retains its padded copies."""
    _need(type(parent) is bytes and sha(parent) == PARENT, "unexpected J8 parent")
    text = parent.decode("utf-8")
    start = text.index(
        "template <ggml_type type, int J, bool fallback, bool fixup, ggml_prec prec_src1, bool has_fusion>"
    )
    end = text.index("\n}\n", start) + 3
    helper = text[start:end]
    _need(
        helper.count(_COPY) == 2 and helper.count("__syncthreads();") == 4,
        "unexpected synchronization",
    )
    helper = profile_mmq._once(
        helper, "void mul_mat_q_process_tile(", "void " + _PRIVATE + "("
    )
    helper = profile_mmq._once(
        helper,
        "    for (int kb0 = kb0_start;",
        _GUARD + "    for (int kb0 = kb0_start;",
    )
    helper = helper.replace(
        _COPY, "                if (l < J * MMQ_TILE_Y_K) { tile_y[l] = by0[l]; }"
    )
    # Insert AFTER all original device kernels. Placing the clone next to
    # its generic helper shifts the source lines used by NO_DEVICE_CODE.
    text = profile_mmq._once(
        text, profile_fixed._KERNEL, helper + "\n" + profile_fixed._KERNEL
    )
    # Change only the dedicated SM86 wrapper. Keep the original route available.
    call = "mul_mat_q_process_tile<GGML_TYPE_Q4_K, J, false, false, GGML_PREC_Q8, true>"
    text = profile_mmq._once(
        text, call, call.replace("mul_mat_q_process_tile", _PRIVATE)
    )
    _need(text.count("im_fixed_mmq") == 2, "unexpected fixed wrapper")
    text = text.replace("im_fixed_mmq", "im_bounded_mmq")
    return text.encode()


def worker():
    return profile_mmq._once(
        profile_fixed.worker(profile_fixed.MODE).decode(),
        "im_fixed_mmq<8>",
        "im_bounded_mmq<8>",
    ).encode()


def _target(stock, previous, candidate):
    _need(
        stock["routed"] == STOCK and profile_fixed._target(previous, stock) == PREVIOUS,
        "unrecognized control or previous J8 device code",
    )
    _need(
        set(candidate) == set(stock) | {SYMBOL}
        and all(candidate[k] == v for k, v in stock.items()),
        "stock kernel changed",
    )
    _need(candidate[SYMBOL] not in previous.values(), "no distinct device code")
    return candidate[SYMBOL]


def _plan(advice):
    _need(
        advice["kind"] == profile_feedback.KIND
        and advice["serving_authorized"] is advice["g2"] is False
        and advice["qualification_required"] is True
        and advice["cells"] == 198
        and advice["scope"]["build"] == profile_trial.PREFIX_BUILD,
        "unverified feedback",
    )
    # A shared memory-traffic experiment is only relevant for a cross-shape loss.
    # Preserve the order diagnosis as a separate task, never infer causation.
    targets = advice["targets"]
    _need(
        advice["next_investigation"] == "compare-launch-orders"
        and len(targets) >= 2
        and targets[0]["blocks"] >= 2
        and all(r["reversed_order_gain"] > 0 for t in targets for r in t["failures"]),
        "no recurring cross-shape launch-order loss",
    )
    return {
        "diagnostic_first": [t["rows"] for t in targets],
        "investigation": advice["next_investigation"],
        "receipt": advice["scope"]["receipt"],
        "feedback_sha256": sha(encode(advice)),
    }


def build(archive, digest, store, previous, tree, destination, *, libraries=None):
    """Revalidate the archive and local journal before generating or compiling any probe."""
    advice = profile_feedback.replay(archive, digest, store, previous, restart=True)
    plan = _plan(advice)
    layout = footprint()
    padding = _padding(tree)
    objcopy = shutil.which("objcopy")
    _need(objcopy, "objcopy required")
    headers = layout_lab._headers(tree)
    parent = profile_fixed.generate(headers[layout_lab.TARGET])
    proposal = specialize(parent)
    compiler = shutil.which("nvcc")
    _need(compiler, "nvcc required")
    root = Path(destination).absolute()
    _need(root.resolve() == root, "invalid experiment directory")
    root.mkdir(mode=0o700, exist_ok=False)
    for name, data in headers.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    flags = [Path(compiler).resolve(), *layout_lab.SERVICE_FLAGS, "panel.cu"]
    version = (
        layout_lab._run([flags[0], "--version"], root, timeout=15)
        .decode()
        .strip()
        .splitlines()[-1]
    )
    arms = {}
    code = {}
    for name, header, program in (
        ("stock", headers[layout_lab.TARGET], profile_fixed.worker()),
        ("fixed-k", parent, profile_fixed.worker(profile_fixed.MODE)),
        (MODE, proposal, worker()),
    ):
        (root / layout_lab.TARGET).write_bytes(header)
        (root / "panel.cu").write_bytes(program)
        cubin = name + ".cubin"
        layout_lab._run([*flags, "--cubin", "-o", cubin], root, timeout=120)
        native = (root / cubin).read_bytes()
        code[name] = profile_mmq._code(native, 8)
        if name == MODE:
            _target(code["stock"], code["fixed-k"], code[MODE])
        layout_lab._run([*flags, "-o", name], root, timeout=120)
        image = name + ".fatbin"
        layout_lab._run(
            [
                Path(objcopy).resolve(),
                "-O",
                "binary",
                "--only-section=.nv_fatbin",
                name,
                image,
            ],
            root,
        )
        embedded = _embedded((root / image).read_bytes(), native)
        symbol = {"stock": "routed", "fixed-k": profile_fixed.SYMBOL, MODE: SYMBOL}[
            name
        ]
        arms[name] = {
            "header": sha(header),
            "device_code": code[name][symbol],
            "worker": sha(program),
            "binary": sha((root / name).read_bytes()),
            "embedded_cubin": embedded,
        }
    fixtures = {}
    for n in profile_feedback.ROWS:
        inputs = profile_panel.payload(n)
        outputs = [
            layout_lab._run(
                [root / name, "--host"], root, payload=inputs, libraries=libraries
            )
            for name in arms
        ]
        _need(outputs[0] == outputs[1] == outputs[2], "host reference mismatch")
        profile_panel.numerical(n, outputs[0])
        _need(
            outputs[0] == (Path(previous) / f"{n}.host").read_bytes(),
            "archived fixture drift",
        )
        fixtures[str(n)] = {"input": sha(inputs), "host": sha(outputs[0])}
    result = {
        "mode": MODE,
        "plan": plan,
        "layout": layout,
        "padding": padding,
        "arms": arms,
        "nvcc": version,
        "unchanged_stock_sections": len(code["stock"]),
        "fixtures": fixtures,
        "device_measurements": 0,
        "serving_authorized": False,
        "g2": False,
    }
    (root / "compile-only.json").write_bytes(encode(result))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "digest", "store", "previous", "tree", "destination"):
        p.add_argument(name, type=str if name == "digest" else Path)
    p.add_argument("--libraries", type=Path)
    print(json.dumps(build(**vars(p.parse_args())), sort_keys=True, allow_nan=False))
