"""Reconcile the MoE activation and destination geometry before a writer check."""

from hashlib import shake_256
from struct import pack, unpack_from

from ironmule._experience_store import sha

from . import dream_full238 as prior
from . import dream_mma234 as plan
from . import dream_mma235 as stock
from .dream_match import need

DIRECTORY = "2121ae6df42739fc41f3cb275ed430dec7dc879b9c2f30765ecf33c152fdf3b6"
ROOT = "ggml/src/ggml-cuda/"
SOURCES = {
    "src/models/qwen35moe.cpp": (
        "09b895f635830ae17f5fa8f4a7bd1bb5e18483efbc01e5da73768230ae8d9a25",
        4,
        34,
        467,
        484,
    ),
    "src/llama-model.cpp": (
        "8a3ed4ec50fd06350dccf511c4bc9876845a8546deac7d947a0baaacdcd97617",
        1604,
        1604,
        1701,
        1703,
        4194,
        4200,
    ),
    "src/llama-graph.cpp": (
        "995eb5cb26f9ace83b572d5807b7b9d0149964d60b5acbaca8fe3ee374ddc729",
        2548,
        2599,
    ),
    "ggml/include/ggml.h": (
        "9ba0f37a0484427e7c211d07f37adaa031598814b973a36a313d201fe260f3f4",
        468,
        477,
    ),
    "ggml/src/ggml.c": (
        "270b6c6203c2b62e731abd0d0ba3f329b167abc004c243474920b6060603e2dd",
        1863,
        1864,
        2920,
        2944,
        3075,
        3080,
        3443,
        3447,
    ),
    ROOT + "ggml-cuda.cu": (
        "4c48e732193316500715ef10ef7db752367c9a9d9cbb0cd72dde1720f077c121",
        5002,
        5016,
        5042,
        5049,
    ),
    ROOT + "unary.cuh": (
        "a8c7e041000ba4e90b37842a3d21003a6d4f83808a118bcb96f86c183ba84e52",
        98,
        100,
        125,
        135,
    ),
    ROOT + "mmq.cuh": (
        stock.PINS["mmq.cuh"],
        445,
        457,
        511,
        583,
        1114,
        1133,
        1200,
        1218,
        1564,
        1573,
    ),
    ROOT + "mma.cuh": (stock.PINS["mma.cuh"], 227, 271),
    ROOT + "mmid.cu": (stock.PINS["mmid.cu"], 52, 62, 222, 236),
    ROOT + "mmq.cu": (stock.PINS["mmq.cu"], 205, 205, 232, 232, 320, 324, 384, 390),
    ROOT + "mmq-config-ampere.cuh": (
        stock.PINS["mmq-config-ampere.cuh"],
        162,
        162,
        179,
        179,
    ),
}
NCASES = 14


def extract(root):
    sections = {}
    for path, (pin, *ranges) in SOURCES.items():
        raw = (root / path).read_bytes()
        need(sha(raw) == pin, "source mismatch")
        lines = raw.decode().splitlines()
        it = iter(ranges)
        sections[path] = [
            "\n".join(lines[lo - 1 : hi]) for lo, hi in zip(it, it, strict=True)
        ]
    return sections


def directory(raw):
    need(type(raw) is bytes and sha(raw) == DIRECTORY, "wrong GGUF directory")
    pos = 0
    names = set()
    expected = {
        f"blk.{layer}.ffn_{role}_exps.weight": sig
        for layer in range(40)
        for role, sig in (
            ("up", (12, 2048, 512, 256)),
            ("gate", (12, 2048, 512, 256)),
            ("down", (13, 512, 2048, 256)),
        )
    }
    for _ in range(733):
        length = unpack_from("<Q", raw, pos)[0]
        pos += 8
        name = raw[pos : pos + length].decode()
        pos += length
        rank = unpack_from("<I", raw, pos)[0]
        pos += 4
        dims = unpack_from("<" + "Q" * rank, raw, pos)
        pos += 8 * rank
        kind, offset = unpack_from("<IQ", raw, pos)
        pos += 12
        need(
            name not in names and not offset % 4 and ".ffn_gate_up_exps." not in name,
            "ambiguous tensors",
        )
        names.add(name)
        if name in expected:
            need(expected.pop(name) == (kind, *dims), "wrong projection")
    need(not expected and pos == len(raw), "missing expert")
    return {"separate_layers": 40, "projections": 120, "directory": DIRECTORY}


def contract(files):
    need(set(files) == set(SOURCES), "incomplete graph")
    config, graph = files["src/models/qwen35moe.cpp"]
    initial, load, separate = files["src/llama-model.cpp"]
    activation = files["src/llama-graph.cpp"][0]
    abi = files["ggml/include/ggml.h"][0]
    ids = files["ggml/src/ggml.c"]
    fuse, call = files[ROOT + "ggml-cuda.cu"]
    silu, glu = files[ROOT + "unary.cuh"]
    need(
        "swiglu_clamp" not in config
        and "LLM_FFN_SILU, true" in graph
        and "swiglu_clamp_exp.end(),   0.0f" in initial
        and "load_arch_hparams" in load
        and "ffn_gate_up_exps == nullptr" in separate
        and "limit > eps" in activation
        and "ggml_swiglu_split(ctx0, cur, up)" in activation
        and abi.splitlines()[3].strip() == "GGML_GLU_OP_SWIGLU,"
        and "a, b, GGML_GLU_OP_SWIGLU, false" in ids[2]
        and "gate = glu->src[0]" in fuse
        and "up   = glu->src[1]" in fuse
        and "ggml_get_glu_op(glu)" in call
        and "x / (1.0f + expf(-x))" in silu
        and "return up * ggml_cuda_op_silu_single(gate);" in glu,
        "different GLU",
    )
    return {
        "operation": "SWIGLU",
        "enum": 2,
        "swapped": False,
        "clamp": False,
        "device_parameters": None,
    }


def cases(image, ranks, proof):
    for tag, ids in prior.cases(ranks, proof):
        if tag[0] != "synthetic":
            yield tag, ids
    # Deal one expert of each size 1..16 across 17 tokens.
    runs = bytes(i for i in range(1, 17) for _ in range(i))
    yield ("tails", 17), b"".join(runs[i::17] for i in range(17))
    seed = bytes.fromhex(image)

    def row(i):
        keys = shake_256(b"glu242/holdout" + seed + bytes([i])).digest(256 * 4)
        return bytes(sorted(range(256), key=lambda j: keys[4 * j : 4 * j + 4])[:8])

    yield ("blind", 97), b"".join(row(i) for i in range(97))


def salt(image):
    need(
        type(image) is str and len(image) == 64 and bytes.fromhex(image).hex() == image,
        "wrong image",
    )
    return int(image[:2], 16)


def prepare(image, ranks, proof):
    buf = bytearray(pack("<ii", NCASES, salt(image)))
    rows = []
    for i, (tag, ids) in enumerate(cases(image, ranks, proof)):
        _, packet = plan.mapping(ids)
        jobs = plan.group(packet[1])
        stamp = plan.certify(ids, packet, jobs)
        n = len(ids)
        seats = packet[2] + [n] * 7
        buf += pack("<3i", i, n, len(jobs)) + ids
        for job in jobs:
            buf += pack("<4i", *job[:4])
        buf += pack(f"<{n + 7}i", *seats)
        rows.append({"tag": list(tag), **stamp, "routes": n})
    need(
        len(rows) == NCASES and len({tuple(r["tag"]) for r in rows}) == NCASES,
        "different study",
    )
    return bytes(buf), rows
