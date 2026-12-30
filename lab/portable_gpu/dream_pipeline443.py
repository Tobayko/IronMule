"""Retain complete nvdisasm transcripts for long J16 bodies.

The older reader accepts 256 KiB. A full record emits two fixed lines
per instruction, including 90 or 91 spaces before the upper half.
Remove all but one such space, reversibly, before invoking the unchanged reader.
The original stdout remains hash-bound to the namespace receipt.
"""

from ironmule._experience_store import sha

from . import dream_bank280 as machine
from . import dream_pipeline440 as gen
from .dream_match import need

FIRST = "6bf5cac7965a4539c21abf00eea1a61b3e35a47d2b7ea2d2c00f199a6d5977d4"
MESSAGE = "f552346b8555fb8e86ece8531a51f1dccb4d5a1815762eeb86aaba97423c5081"
READER = "f34aaf550eb7d7e48a5243e8038e9294758831e8d9c9f7377885847a1788e722"


def compact(stream, image, arm):
    need(
        type(stream) is bytes and image["section"] == gen.symbol(arm), "unbound section"
    )
    if len(stream) <= 256 << 10:
        return stream
    size = image["bytes"]
    need(
        arm in ("j16p4", "j16x4")
        and type(size) is int
        and size % 16 == 0
        and 1120 <= size // 16 <= 1200,
        "wrong wide payload",
    )
    head = machine.HEAD.encode("ascii") + b"\n"
    stride = (len(stream) - len(head)) // (size // 16)
    need(
        stream.startswith(head)
        and stride in (230, 232)
        and len(stream) == len(head) + stride * (size // 16),
        "wrong disassembly size",
    )
    line_size = stride // 2
    padding = b" " * (line_size - 26)
    result = bytearray(head)
    for address in range(0, size, 16):
        pos = len(head) + (address // 16) * stride
        line, high = (
            stream[pos : pos + line_size],
            stream[pos + line_size : pos + stride],
        )
        need(
            line.startswith(f"        /*{address:04x}*/ ".encode("ascii"))
            and line.endswith(b"*/\n")
            and high.startswith(padding + b" /* 0x")
            and high.endswith(b" */\n")
            and line.count(b"\n") == high.count(b"\n") == 1,
            "noncanonical instruction",
        )
        result.extend(line + high[len(padding) :])
    need(len(result) <= 256 << 10, "reader limit")
    return bytes(result)


def parse(stream, image, arm):
    return machine.parse(compact(stream, image, arm), image)


def interruption(raw):
    need(
        sha(raw["disasm440.py"]) == READER
        and sha(raw["disasm440.err"]) == MESSAGE
        and sha(raw["first443.monitor"]) == FIRST,
        "missing first read",
    )
    return {
        "arm": "j16p4",
        "reader_bytes": 256 << 10,
        "fault": "text_length",
        "partial_monitor": FIRST,
        "first_stdout_preserved": False,
        "elapsed_ns": None,
        "recompiled": False,
        "disassembly_repeated": True,
        "gpu_execution": False,
    }
