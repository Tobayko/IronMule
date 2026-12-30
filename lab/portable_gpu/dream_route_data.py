"""Reproduce the four-block CPU input from a private, full pinned GGUF."""

import hashlib
import json
import os
import struct
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_delta_gpu as archive
from . import dream_expert_shape as header
from . import kernel_profile
from .dream_match import need

FULL = "3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375"
EXCERPT = "9034de286327d78fdb1c2e9c94d623443549b7ca12e967f361900c903ddfa11c"
SIZE = 3073228608
BASE = 10948160
OFFSET = 10989696
SEEDS = (44021, 44117)
STEPS = {"tail2": 2, "copy2": 2, "2+14": 1}
FORECAST = "53ca9f65ee78300b1aa8843d34ad688e129c151621c8d9d896faf19cac6058f5"
CONTRACT = "2eb64ba8056cac5b8245e7b83d787c11bcbba73dde50e48ef9934cf010a2e19d"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def validate(path):
    need(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == SIZE
        and digest(path) == EXCERPT,
        "unauthorized four-block model",
    )


def excerpt(source, dest):
    """Private, one-way extraction. Weights never enter the evidence archive."""
    need(
        source.is_file()
        and not source.is_symlink()
        and source.stat().st_size == 22016023168
        and digest(source) == FULL,
        "unexpected full model",
    )
    with source.open("rb") as f:
        raw = f.read(header.SIZE)
        header.inspect(raw)
        # Three global tensors and the first 76-3 descriptors. The pinned
        # table is already ordered by byte offset. All relative offsets stay fixed.
        at = 10943439
        for _ in range(76):
            size = struct.unpack_from("<Q", raw, at)[0]
            at += 8 + size
            dims = struct.unpack_from("<I", raw, at)[0]
            at += 4 + dims * 8 + 4 + 8
        need(
            raw[at + 8 :].startswith(b"blk.4.attn_gate.weight") and at <= BASE,
            "descriptor boundary",
        )
        prefix = bytearray(raw[:at]).ljust(BASE, b"\x00")
        need(struct.unpack_from("<I", prefix, 984) == (40,), "wrong layer count")
        struct.pack_into("<Q", prefix, 8, 76)
        struct.pack_into("<I", prefix, 984, 4)
        f.seek(OFFSET)
        with os.fdopen(
            os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
        ) as w:
            w.write(prefix)
            left = SIZE - BASE
            while left:
                chunk = f.read(min(1 << 22, left))
                need(chunk, "short source")
                w.write(chunk)
                left -= len(chunk)
    validate(dest)


def inputs(tok, path):
    blob = archive.generation_bundle._read(Path(path).absolute(), 4 << 20)
    need(sha(blob) == archive.CAPTURE, "capture changed")
    result = []
    with ZipFile(BytesIO(blob)) as z:
        need(json.loads(z.read("scope.json"))["model"] == FULL, "wrong source model")
        for seed in SEEDS:
            panel = kernel_profile.panel(seed)
            for wave, count in STEPS.items():
                tasks, _ = panel[wave]
                doc = json.loads(z.read(f"{seed}-{wave}.json"))
                prompts = [
                    tok.apply_chat_template(
                        [{"role": "user", "content": t.prompt}],
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    for t in tasks
                ]
                need(
                    sha(encode(prompts)) == doc["prompt_sha256"]
                    and list(map(len, prompts)) == doc["lengths"]
                    and doc["profiled"] == doc["reference"],
                    "different prompts or baseline answers",
                )
                answers = []
                for task, r in zip(tasks, doc["reference"], strict=True):
                    ids = tok.encode(task.expected)
                    choices = [
                        ids + [end]
                        for end in tok.eos_token_ids
                        if sha(encode([ids + [end], "eos"])) == r["digest"]
                    ]
                    need(
                        len(choices) == 1
                        and r["correct"]
                        and r["reason"] == "eos"
                        and len(choices[0]) == r["tokens"]
                        and task.grade(tok.decode(ids)),
                        "unmatched reference tokens",
                    )
                    answers.append(choices[0])
                need(
                    min(len(row) for row in answers[:2]) > count, "insufficient prefix"
                )
                result.append((seed, wave, prompts[:2], answers[:2]))
    return result
