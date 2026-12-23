"""Restrict a disposable live-Y build to contiguous eight-way broadcast.

Replay the pinned expert mapper on a serial CPU warp model. The lab tests
addressing with tagged inputs, without measuring speed or registering a backend.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from ironmule._experience_store import encode, sha

from . import (
    generation_bundle,
    layout_lab,
    profile_feedback,
    profile_fixed,
    profile_mmq,
    profile_trial,
    profile_y_copy,
)
from . import (
    profile_live_y as live,
)
from . import (
    profile_routes as routes,
)

PARENT = "a23081c07a739b572b563fde6985488ee40a5afeb8061ffaa8993dd6db53efef"
PINS = {
    **routes._PINS,
    "common.cuh": "6f5c60a103f55b2cfe0019582ccd0cc8154a53b35d2968a17b193dd065616d3c",
    "quantize.cu": "57f9d28b6c41d98119b4ff54c5d2ebdfe827b8d8e580156ebdf2f233fa06172a",
}
# In the pinned routed mmq.cu, s12 is ne11 * 576 words per token.
# s13/s12 gives the token count before flattening. Combined with ne_get_rows
# this distinguishes e.g. 29*8 slots from 58*4. The fallback stays in place.
_EXTRA = """args.x && args.dst && args.ncols_dst > 0 && args.ncols_dst <= 880 &&
                    args.stride_sample_x == 1048576 &&
                    args.stride_channel_y == 576 && args.stride_sample_y == (args.ncols_dst / 8) * 576 &&
                    args.stride_channel_dst == 4096 && args.stride_sample_dst == args.ncols_dst * 512 &&
                    """


def _need(condition, reason):
    if not condition:
        raise ValueError(f"invalid broadcast experiment ({reason})")


def dispatch():
    anchor = "args.y && reinterpret_cast<uintptr_t>(args.y) % 16 == 0"
    return profile_mmq._once(live._dispatch(), anchor, _EXTRA + anchor)


def specialize(parent):
    """Preserve every device function and only narrow the host-side guard."""
    _need(type(parent) is bytes and sha(parent) == PARENT, "unverified live Y")
    return profile_mmq._once(parent.decode(), live._dispatch(), dispatch()).encode()


def _sources(tree):
    root = Path(tree) / "ggml/src/ggml-cuda"
    sources = {}
    for name, pin in PINS.items():
        data = generation_bundle._read(root / name, 1 << 20)
        _need(sha(data) == pin, "producer source")
        sources[name] = data.decode()
    return sources


def _statement(source, prefix):
    start = source.index(prefix)
    return source[start : source.index(";", start) + 1]


def _instrument(sources, header):
    """Compile the original mapper body with CPU collectives and tagged Q8 addresses."""
    _need(
        sha(header)
        == "4fdc894a05c5e0a0deff47acac5217c6d62cdd25e1cd99555ffac4128c3cdf4a",
        "unexpected guarded header",
    )
    header = header.decode()
    common, producer = sources["common.cuh"], sources["mmid.cu"]
    host, quant = sources["mmq.cu"], sources["quantize.cu"]
    mapper = producer[
        producer.index("// To reduce shared") : producer.index(
            "template <int n_expert_used_template>\nstatic void launch_mm_ids_helper"
        )
    ]
    mapper = profile_mmq._once(
        mapper,
        "extern __shared__ char data_mm_ids_helper[];\n    mm_ids_helper_store * store = (mm_ids_helper_store *) data_mm_ids_helper;",
        "static std::vector<mm_ids_helper_store> scratch;\n"
        "    if (threadIdx.x == 0 && pass != 2) {\n"
        "        // Fresh, exact-sized allocation. An unwritten slot cannot be a valid token.\n"
        "        std::vector<mm_ids_helper_store>(ne_store, mm_ids_helper_store(0x3fffff,1023)).swap(scratch);\n"
        "    }\n"
        "    assert(scratch.size() == size_t(ne_store));\n"
        "    mm_ids_helper_store * store = scratch.data();",
    )
    tile = sources["mmid.cuh"]
    start = host.rindex("    const int64_t s12 = use_native_fp4")
    scatter = quant[quant.index("static __global__ void quantize_mmq_q8_1(") :]
    scatter = scatter[scatter.index("const int64_t i = ids[(int64_t) blockIdx.x") :]
    helper = header.split("void im_process_live_y(")[1].split("\n}\n")[0]
    bases = [s.strip() for s in helper.splitlines() if "const int * by0 =" in s]
    _need(len(bases) == 2 and helper.count(live._ASYNC) == 2, "transfer")
    wrapper = header.split("void im_live_mmq(")[1].split("\n}\n")[0]

    def condition(launch):
        prefix = launch[: launch.index("im_live_mmq<8><<<")]
        return prefix + "return true;\n            }\n        }"

    fragments = {
        "DIVISION": common[
            common.index("static const uint3 init_fastdiv_values") : common.index(
                "static __device__ __forceinline__ uint32_t fastmodulo"
            )
        ],
        "TILE_TYPE": tile[
            tile.index("struct ggml_cuda_mm_id_tile_spec") : tile.index(
                "void ggml_cuda_launch_mm_ids_helper"
            )
        ],
        "MAPPER": mapper,
        "MMQ_ARGS": header[
            header.index("struct mmq_args {") : header.index(
                "static size_t mmq_get_nbytes_shared("
            )
        ],
        "OLD_BRANCH": condition(live._dispatch()),
        "NEW_BRANCH": condition(dispatch()),
        "ROWS": _statement(host, "const int64_t ne_get_rows ="),
        "COUNT": _statement(host, "const int ntj = (ne_get_rows"),
        "ARGS_INIT": host[
            start : host.index("fusion_device};", start) + len("fusion_device};")
        ],
        "SCATTER": scatter[
            : scatter.index(";", scatter.index("ib = k_block*ne1 + i;")) + 1
        ],
        "OFFSET": _statement(wrapper, "const int offset_y ="),
        "FIRST": bases[0].replace("const int * by0 =", "by0 ="),
        "SECOND": bases[1].replace("const int * by0 =", "by0 ="),
        "LENGTHS": ",".join(map(str, profile_feedback.ROWS)),
    }
    source = generation_bundle._read(
        Path(__file__).with_name("live_routes.cpp.in"), 1 << 20
    ).decode()
    for key, body in fragments.items():
        source = profile_mmq._once(source, f"@{key}@", body)
    _need(
        sha(source.encode())
        == "6c39d34af5ca43adb706b97d8b2ae62f4ace858e383b30fdb93dc446d9339f50",
        "unverified host instrumentation",
    )
    return source.encode()


def inputs(n):
    """39 synthetic routing maps. Include density extremes, empty tails and skew."""
    _need(type(n) is int and n in profile_feedback.ROWS, "rows")
    token = np.arange(n)[:, None]
    slot = np.arange(8)[None, :]
    picks = np.empty((routes.LAYERS, n, 8), dtype="<i4")
    picks[0] = (8 * token + slot) % 256
    picks[1] = 248 + slot
    picks[2] = slot
    picks[3] = np.where(slot < 7, slot, np.where(token == n - 1, 255, 7 + token))
    picks[4] = np.where(token <= slot, 248 + slot, slot)
    for layer in range(5, routes.LAYERS):
        # Cyclically permute the distinct slots, then map onto a subset of
        # experts with an odd stride, a permutation modulo 256.
        pool = (9, 13, 31, 64, 127, 251, 256)[layer % 7]
        perm = (slot + token * layer) % 8
        used = (token * (layer + 1) + perm) % pool
        picks[layer] = (used * (2 * layer + 1) + 17 * layer) % 256
    return picks


def validate(n, picks, tables, dest, inverse):
    """Use a stable sort of token-major slots as an independent routing oracle."""
    _need(type(n) is int and n in profile_feedback.ROWS, "rows")
    size = 8 * n
    _need(
        picks.shape == (routes.LAYERS, n, 8)
        and picks.dtype == np.dtype("<i4")
        and picks.min() >= 0
        and picks.max() < routes.EXPERTS
        and np.all(np.diff(np.sort(picks, axis=-1), axis=-1) > 0),
        "top eight",
    )
    routes._validate(tables, dest, n, 8)
    _need(inverse.shape == dest.shape and inverse.dtype == dest.dtype, "inverse format")
    labels = picks.reshape(routes.LAYERS, size)
    order = np.argsort(labels, kind="stable", axis=1)
    _need(np.array_equal(order, dest), "destination rank")
    _need(
        np.all(np.take_along_axis(inverse, order, axis=1) == np.arange(size)),
        "inverse rank",
    )
    sorted_labels = np.take_along_axis(labels, order, axis=1)
    # Verify expert identity against the original routes, even across seams.
    histogram = np.zeros(9, dtype=np.int64)
    offsets = set()
    for table, experts in zip(tables, sorted_labels, strict=True):
        widths = table[:, 2] - table[:, 1]
        _need(np.all((widths >= 0) & (widths <= 8)), "width")
        histogram += np.bincount(widths, minlength=9)
        active = table[widths > 0]
        owners = np.repeat(active[:, 0], widths[widths > 0])
        indices = np.concatenate(
            [np.arange(lo, hi) for _, lo, hi, _ in active.tolist()]
        )
        _need(np.array_equal(experts[indices], owners), "expert identity")
        offsets.update((active[:, 1] % 8).tolist())
    _need(offsets == set(range(8)) and histogram.min() > 0, "insufficient coverage")
    return {
        "rows": n,
        "by_width": histogram.tolist(),
        "offsets": sorted(offsets),
        "slots": routes.LAYERS * size,
        "input": sha(picks.tobytes()),
        "tiles": sha(tables.tobytes()),
        "dest": sha(dest.tobytes()),
        "inverse": sha(inverse.tobytes()),
    }


def audit(raw):
    offset = 0
    shapes = []
    for n in profile_feedback.ROWS:
        words = routes._words(n, 8) + 8 * n
        count = routes.LAYERS * words
        data = np.frombuffer(raw, "<i4", count=count, offset=offset).reshape(
            routes.LAYERS, words
        )
        offset += count * 4
        tables = data[:, : -16 * n].reshape(routes.LAYERS, 256 + n, 4)
        shapes.append(
            validate(n, inputs(n), tables, data[:, -16 * n : -8 * n], data[:, -8 * n :])
        )
    _need(offset == len(raw), "trailing output")
    return shapes


def check(tree, destination, *, sanitize=False):
    """Run the pinned mapper offline. Never launch GPU work or authorize serving."""
    _need(type(sanitize) is bool, "sanitizer option")
    profile_trial.prefix_sources()
    compiler = shutil.which("c++")
    _need(compiler, "missing C++ compiler")
    sources = _sources(tree)
    parent = live.specialize(
        profile_y_copy.specialize(profile_fixed.generate(sources["mmq.cuh"].encode()))
    )
    header = specialize(parent)
    source = _instrument(sources, header)
    root = Path(destination).absolute()
    _need(root.resolve() == root, "invalid directory")
    root.mkdir(mode=0o700, exist_ok=False)
    (root / "routes.cpp").write_bytes(source)
    flags = ["-std=c++17", "-O2"]
    if sanitize:
        flags.extend(
            ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-no-pie"]
        )
    layout_lab._run(
        [Path(compiler).resolve(), *flags, "routes.cpp", "-o", "routes"],
        root,
        timeout=90,
    )
    payload = b"".join(inputs(n).tobytes() for n in profile_feedback.ROWS)
    raw = layout_lab._run([root / "routes"], root, payload=payload, timeout=120)
    report = {
        "mode": "live-y-broadcast-v1",
        "shapes": audit(raw),
        "header": sha(header),
        "producer": PINS,
        "source": sha(source),
        "input": sha(payload),
        "output": sha(raw),
        "flags": flags,
        "synthetic_routes": True,
        "device_measurements": 0,
        "serving_authorized": False,
        "g2": False,
    }
    _need(
        report["output"]
        == "a9caef44f934f3cdf5a87e52bd0f10382363e368fece92a6e2217425b66c9348",
        "unexpected producer output",
    )
    (root / "routes.i32").write_bytes(raw)
    (root / "routes.json").write_bytes(encode(report))
    return report


def build(archive, digest, store, previous, tree, destination):
    """Emit an isolated image only after replay, producer checks and host sanitizers."""
    diagnosis = live.replay(archive, digest, store, previous)
    _need(
        diagnosis["hypothesis"] == live.MODE
        and diagnosis["g2"] is diagnosis["serving_authorized"] is False
        and diagnosis["device_measurements"] == 0,
        "diagnosis",
    )
    compiler = shutil.which("nvcc")
    _need(compiler, "nvcc")
    headers = layout_lab._headers(Path(tree))
    parent = live.specialize(
        profile_y_copy.specialize(profile_fixed.generate(headers[layout_lab.TARGET]))
    )
    headers[layout_lab.TARGET] = specialize(parent)
    worker = live.worker()
    _need(
        sha(worker)
        == "0d46abca1c6ea8586c0c3c78508a9f88cbdfba474dd052a71511a34219e8d739",
        "worker",
    )
    root = Path(destination).absolute()
    report = check(tree, root, sanitize=True)
    _need(report["header"] == sha(headers[layout_lab.TARGET]), "caller drift")
    for name, data in headers.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    (root / "panel.cu").write_bytes(worker)
    flags = [Path(compiler).resolve(), *layout_lab.SERVICE_FLAGS, "panel.cu"]
    layout_lab._run([*flags, "--cubin", "-o", "panel.cubin"], root, timeout=120)
    image = (root / "panel.cubin").read_bytes()
    target = live._code(image)
    _need(
        sha(image) == "751e985edd3140ee2646a3cd0ee30d6526f8854366f8bc6a356880d7e0350351"
        and target
        == "2c6cab4cc1f5ff8438d6cf9b4a7c0dade16ada6609fe4126fa7d7e748bff978b",
        "changed device code",
    )
    result = {
        "mode": report["mode"],
        "diagnosis": sha(encode(diagnosis)),
        "receipt": diagnosis["plan"]["receipt"],
        "host_check": sha(encode(report)),
        "header": report["header"],
        "worker": sha(worker),
        "native": sha(image),
        "device_code": target,
        "device_measurements": 0,
        "serving_authorized": False,
        "g2": False,
    }
    (root / "compile-only.json").write_bytes(encode(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "digest", "store", "previous", "tree", "destination"):
        parser.add_argument(name, type=str if name == "digest" else Path)
    print(encode(build(**vars(parser.parse_args()))).decode())
