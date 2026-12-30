"""One fixed arithmetic integration study. The V222 repair is immutable."""

from hashlib import shake_256
from pathlib import Path
from struct import pack

from ironmule._experience_store import sha

from . import dream_exact225_memory as prior
from . import dream_packet213 as routes
from .dream_match import need

WIDTH = 2048
CHANNELS = 512
LENGTHS = (110, 52, 298)
ROWS = sum(LENGTHS)
BLOCKS = WIDTH // 256
WEIGHT_BYTES = CHANNELS * BLOCKS * 144
INPUT_BYTES = ROWS * BLOCKS * 292
EXTENT = (
    8
    + WEIGHT_BYTES
    + 256 * 32
    + INPUT_BYTES
    + 16
    + 36 * (32 + 3 * 32)
    + 6 * 2 * ROWS * 8 * 2
    + 8
)
CRYPTO = "8ae56f0a9481280a68c19f59809cd242a07a91ad7142944d21a878221992244b"


def generate(raw):
    need(type(raw) is bytes and sha(raw) == prior.PINS["repair.cpp"], "foreign kernel")
    program = raw[: raw.index(b"int main() {")]
    body = Path(__file__).with_suffix(".cpp").read_bytes()
    need(
        b"static int repair(" in program and b"static int repair(" not in body,
        "changed panel",
    )
    return program + body


def picks(data, proof):
    result = []
    for case, n, slot, _, ids in routes.cases(data, proof, "blind"):
        need(
            case // 2 in range(27, 36)
            and len(ids) == 8 * n
            and n == LENGTHS[(case - 54) // 6]
            and slot == case % 2,
            "foreign projection",
        )
        result.append((case, n, slot, ids))
    need(sorted(i for i, _, _, _ in result) == list(range(54, 72)), "missing layer")
    return result


def stimuli(image):
    need(
        type(image) is str and len(image) == 64 and bytes.fromhex(image).hex() == image,
        "binary identity",
    )
    seed = b"quantized-scatter-226\0" + bytes.fromhex(image)
    buf = bytearray(shake_256(seed).digest((CHANNELS + ROWS) * WIDTH))
    for row in range(0, ROWS, 9):
        begin = (CHANNELS + row) * WIDTH + ((row // 9) % BLOCKS) * 256
        buf[begin : begin + 256] = b"\x80" * 256
    return bytes(buf)


def schedule(image, data, proof):
    return stimuli(image) + b"".join(
        pack("<3I", i, n, slot) + ids for i, n, slot, ids in picks(data, proof)
    )
