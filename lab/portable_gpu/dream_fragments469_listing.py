"""Bind each J16 nvdisasm stream to its own bytes, symbol and site offsets."""

from . import dream_bank280 as machine
from . import dream_fragments469 as gen
from .dream_match import need


def compact(stream, image, arm):
    need(
        type(stream) is bytes
        and image["section"] == gen.symbol(arm)
        and len(stream) <= 512 << 10,
        "unbound disassembly",
    )
    size = image["bytes"]
    need(
        type(size) is int and 0 < size <= 16 * 2048 and size % 16 == 0,
        "wrong executable length",
    )
    parts = stream.splitlines(keepends=True)
    head = machine.HEAD.encode("ascii") + b"\n"
    need(
        len(parts) == 1 + size // 8
        and parts[0] == head
        and all(64 <= len(s) <= 160 and s.endswith(b"*/\n") for s in parts[1:]),
        "unexpected disassembly shape",
    )
    result = bytearray(head)
    length = len(parts[1])
    for offset in range(0, size, 16):
        low, high = parts[1 + offset // 8 : 3 + offset // 8]
        need(
            len(low) == len(high) == length
            and low.startswith(f"        /*{offset:04x}*/ ".encode("ascii"))
            and high == b" " * (length - 26) + high[-26:]
            and high[-26:].startswith(b" /* 0x"),
            "unknown nvdisasm format",
        )
        result.extend(low + high[-26:])
    need(len(result) <= 256 << 10, "canonical disassembly too large")
    return bytes(result)


def parse(stream, image, arm):
    return machine.parse(compact(stream, image, arm), image)
