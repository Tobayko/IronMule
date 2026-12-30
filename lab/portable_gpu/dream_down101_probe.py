"""Re-run the two upstream dispatch branches on CPU up to the device math call."""

import struct
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_down101_study as study
from .dream_match import need

cuda = study.cuda
HOST = Path(__file__).with_suffix(".cpp")
PROBE = "1526a2ee6753cbb699040c09ee3b5c4df4edea598efed6cfebd754a6486e080d"
SCALARS = [
    "type",
    "prec_src1",
    "cc",
    "nsm",
    "warp_size",
    "J",
    "nti",
    "ntzw",
    "k_chunks",
    "ntiles_dst",
    "tiles_efficiency_percent",
    "config.I",
    "config.J",
    "config.K_vram",
    "config.nthreads",
    "args.type_x",
    "args.ncols_x",
    "args.nrows_x",
    "args.nrows_dst",
    "args.nchannels_x",
    "args.nchannels_y",
    "args.nsamples_x",
    "args.nsamples_y",
    "args.stride_row_x",
    "args.stride_channel_x",
    "args.stride_channel_y",
    "args.stride_channel_dst",
    "args.stride_sample_x",
    "args.stride_sample_y",
    "args.stride_sample_dst",
    "args.ncols_dst",
    "args.ncols_y",
    "args.ntj",
    "args.J_best",
]
FLAGS = [
    "fallback",
    "has_fusion",
    "config.stream_k",
    "args.ids_dst",
    "args.tile_spec",
    "args.x",
    "args.y",
    "args.dst",
    "args.y_scale",
    "args.fusion.gate",
    "args.fusion.x_scale",
    "args.fusion.gate_scale",
]
MUTATIONS = (
    [f"++{k}" for k in SCALARS]
    + [f"{k}=!{k}" for k in FLAGS]
    + [
        "args.ncols_dst=INT64_MAX",
        "args.ntj=INT64_MAX",
        "args.ncols_dst=-1",
        "args.ntj=-1",
    ]
)


def program(raw, profile):
    need(
        sha(raw) == cuda.PIN and sha(HOST.read_bytes()) == PROBE,
        "unverified scheduler or harness",
    )
    text = raw.decode()
    start = text.index(
        "    const uint32_t nti =", text.index("static __global__ void mul_mat_q(")
    )
    end = text.index(
        "    int tmp = fastdiv(kbc,", text.index("    if (kbc >= kbc_stop) {", start)
    )
    body = text[start:end].replace(
        "extern __shared__ int ids_dst_shared[];", "int ids_dst_shared[J];"
    )
    need(
        body.count("mul_mat_q_process_tile<") == 2
        and body.count("ids_dst[col_low + j]") == 2,
        "scheduling drift",
    )
    mutations = "\n".join(
        f"if(change=={i}){{{v};}}" for i, v in enumerate(MUTATIONS, 1)
    )
    choices = []
    for i, arm in enumerate(cuda.ARMS):
        expr = cuda.guard(profile, arm)
        if i:
            changed = cuda.generate(raw, profile, arm)
            need(
                changed.count(("im101_direct = " + expr + ";").encode()) == 1,
                "predicate mismatch",
            )
        choices.append(f"(({expr}) ? {1 << i} : 0)")
    program = HOST.read_text()
    for k, v in (
        ("MUTATIONS", mutations),
        ("PREDICATES", "return " + " |\n".join(choices) + ";"),
        ("DEVICE_SCHEDULER", body),
        ("COUNT", str(len(MUTATIONS))),
    ):
        marker = "/* " + k + " */"
        need(program.count(marker) == 1, "probe template")
        program = program.replace(marker, v)
    return program.encode()


def packet(case, layer, ids):
    n = len(ids) // 8
    j, columns, blocks, _ = cuda.geometry(n)
    table, hist = study.previous.predict.table(ids)
    need(
        len(ids) == 8 * n and len(table) == columns and sum(hist) == columns,
        "descriptor bounds",
    )
    order = sorted(range(len(ids)), key=ids.__getitem__)
    dest = struct.pack(f"<{len(order)}i", *order)
    specs = b"".join(struct.pack("<4i", *v) for v in table)
    live = columns - hist[0]
    padding = sum(max(0, lo + j - len(ids)) for _, lo, hi, _ in table if lo < hi) * 16
    row = {
        "case": list(case),
        "layer": layer,
        "n": n,
        "ntj": columns,
        "j": j,
        "live": live,
        "empty": hist[0],
        "blocks": blocks,
        "active_blocks": 16 * live,
        "routes": sha(ids),
        "dest": sha(dest),
        "specs": sha(specs),
    }
    return (
        struct.pack("<i", n) + ids + dest + specs,
        row,
        [n, live, 16 * live, 16 * hist[0], padding],
    )


def records(blobs):
    samples = []
    for label in ("train-", ""):
        for case, layers in study.streams(
            blobs[label + "reader.json"], blobs[label + "stock.json"]
        ):
            samples.extend(packet(case, i, v) for i, v in enumerate(layers))
    need(len(samples) == 60, "missing inputs")
    return samples


def verify(lines, samples):
    expected = [[512, 3 * len(MUTATIONS)]] + [x[2] for x in samples]
    need(
        lines == "".join(" ".join(map(str, row)) + "\n" for row in expected).encode(),
        "host oracle mismatch",
    )


def run(tree, folder, blobs):
    folder.mkdir(mode=0o700)
    profile = study.proof.training_history._json(blobs["profile.json"])
    code = program(cuda.lab._headers(tree)[cuda.lab.TARGET], profile)
    (folder / "dispatch.cpp").write_bytes(code)
    execute = cuda.lab._run
    execute(
        [
            "g++",
            "-std=c++17",
            "-O1",
            "-g0",
            "-no-pie",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "dispatch.cpp",
            "-o",
            "dispatch",
        ],
        folder,
        timeout=90,
    )
    samples = records(blobs)
    result = execute(
        ["./dispatch"], folder, payload=b"".join(x[0] for x in samples), timeout=90
    )
    verify(result, samples)
    return {
        "source": sha(code),
        "receipt": sha(result),
        "report": result.decode(),
        "payload": sha(b"".join(x[0] for x in samples)),
        "rows": [x[1] for x in samples],
        "device_execution": False,
        **study.p.plan.DENY,
    }
