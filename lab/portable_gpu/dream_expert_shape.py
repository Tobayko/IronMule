"""Verify the frozen GGUF descriptor prefix and the decode routing evidence."""

import json
import struct
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from ironmule._experience_store import sha

from . import dream_match_gpu as gpu
from . import profile_dense_panel as shape
from .dream_match import need

SIZE = 10_989_695
TOP = "e73be4b692bf4a64b786f8e90817eabde96d0d9026815318c0f02c78a82715a2"
META = {
    "block_count": 40,
    "expert_count": 256,
    "expert_used_count": 8,
    "embedding_length": 2048,
    "expert_feed_forward_length": 512,
}
GROUPS = {
    "up": [12, 2048, 512, 256],
    "gate": [12, 2048, 512, 256],
    "down": [13, 512, 2048, 256],
}


def prefix(folder):
    data = bytearray()
    while len(data) < SIZE:
        n = len(data)
        file = folder / (f"meta-{n}.bin" if n else "meta.bin")
        need(file.is_file() and not file.is_symlink(), "missing header")
        with file.open("rb") as f:
            part = f.read(min(SIZE - n, 1 << 20 if n else 1 << 19))
        need(len(part) == min(SIZE - n, 1 << 20 if n else 1 << 19), "partial header")
        data.extend(part)
    return bytes(data)


def inspect(raw):
    need(len(raw) == SIZE and sha(raw) == shape.DESCRIPTORS, "GGUF prefix")
    f = BytesIO(raw)

    def word(t):
        return struct.unpack("<" + t, f.read(struct.calcsize("<" + t)))[0]

    def string():
        return f.read(word("Q")).decode()

    def skip(t):
        if t == 8:
            size = word("Q")
            f.seek(size, 1)
        elif t == 9:
            elem, count = word("I"), word("Q")
            if elem == 8:
                for _ in range(count):
                    skip(8)
            else:
                f.seek(count * widths[elem], 1)
        else:
            f.seek(widths[t], 1)

    widths = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)
    need(f.read(4) == b"GGUF" and word("I") == 3 and word("Q") == 733, "GGUF version")
    meta = {}
    for _ in range(word("Q")):
        name, t = string(), word("I")
        field = name.removeprefix("qwen35moe.")
        if name == "general.architecture":
            need(t == 8 and string() == "qwen35moe", "architecture")
        elif field in META:
            need(t == 4 and field not in meta, "model geometry")
            meta[field] = word("I")
        else:
            skip(t)
    need(meta == META, "missing MoE metadata")
    seen = set()
    expected = {
        f"blk.{layer}.ffn_{role}_exps.weight": props
        for layer in range(40)
        for role, props in GROUPS.items()
    }
    for _ in range(733):
        key = string()
        dims = [word("Q") for _ in range(word("I"))]
        t, offset = word("I"), word("Q")
        if key in expected:
            need(
                key not in seen and offset % 4 == 0 and [t, *dims] == expected[key],
                "expert geometry",
            )
            seen.add(key)
    need(seen == expected.keys() and f.tell() == SIZE, "tensor coverage")
    return {
        "header": shape.DESCRIPTORS,
        "meta": meta,
        "expert_tensors": len(seen),
        "groups": GROUPS,
    }


def inspect_routes(path):
    report = gpu.project(path)
    need(gpu.nominate(report) == "q4", "no matched profile")
    data = gpu.archive.generation_bundle._read(Path(path).absolute(), 4 << 20)
    need(sha(data) == gpu.archive.CAPTURE, "capture changed")
    counts = []
    with ZipFile(BytesIO(data)) as z:
        for seed in (44021, 44117):
            for family, prefixes in (("copy2", [298]), ("tail2", [55, 26])):
                steps = gpu.stream(
                    json.loads(z.read(f"{seed}-{family}.json")), prefixes
                )
                for launches in steps[:2]:
                    top = [
                        i
                        for i, ((name, _, _), _) in enumerate(launches)
                        if "topk_moe_cuda<256, false>" in name
                    ]
                    up = [
                        i
                        for i, (sym, _) in enumerate(launches)
                        if gpu.group(sym) == "q4"
                    ]
                    need(
                        len(top) == len(up) == 40
                        and all(
                            a < b < c
                            for a, b, c in zip(
                                top, up, top[1:] + [len(launches)], strict=True
                            )
                        ),
                        "top-k to Q4 order",
                    )
                    counts.append(len(top))
    return {
        "archive": gpu.archive.CAPTURE,
        "steps": counts,
        "ids_observed": False,
        "strides_observed": False,
    }
