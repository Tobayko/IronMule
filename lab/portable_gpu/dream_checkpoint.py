"""Bounded incremental lab checkpoints for an already authenticated local store.

The codec never opens a database or handles its key. Verify the journal on
both sides of recovery. The checksums here detect damage, not authorship.
"""

from hashlib import sha256
from struct import Struct
from zlib import compress, decompressobj
from zlib import error as ZlibError

PAGE = 4096
CHUNK = 1024 * PAGE
MAX = 16 * CHUNK
HEADER = Struct("<8sI32s32s")
PART = Struct("<II")
INDEX = Struct("<H")
MAGIC = b"IMDATA01"


def _need(ok):
    if not ok:
        raise ValueError("invalid study checkpoint")


def _valid(raw):
    _need(type(raw) is bytes and 0 < len(raw) <= MAX and len(raw) % PAGE == 0)


def pack(parent, current):
    _valid(parent)
    _valid(current)
    _need(len(current) >= len(parent))
    parts = [
        HEADER.pack(
            MAGIC, len(current), sha256(parent).digest(), sha256(current).digest()
        )
    ]
    for base in range(0, len(current), CHUNK):
        changed = []
        for i in range(base, min(base + CHUNK, len(current)), PAGE):
            page = current[i : i + PAGE]
            if parent[i : i + PAGE] != page:
                changed.append(INDEX.pack((i - base) // PAGE) + page)
        payload = compress(b"".join(changed), level=5)
        parts.extend((PART.pack(len(changed), len(payload)), payload))
    return b"".join(parts)


def restore(parent, saved):
    _valid(parent)
    _need(type(saved) is bytes and HEADER.size <= len(saved) <= MAX + CHUNK)
    magic, size, origin, target = HEADER.unpack_from(saved)
    _need(magic == MAGIC and len(parent) <= size <= MAX and size % PAGE == 0)
    _need(sha256(parent).digest() == origin)
    out = bytearray(parent)
    out.extend(bytes(size - len(parent)))
    offset = HEADER.size
    for base in range(0, size, CHUNK):
        _need(offset + PART.size <= len(saved))
        count, length = PART.unpack_from(saved, offset)
        offset += PART.size
        pages = min(CHUNK, size - base) // PAGE
        _need(
            count <= pages
            and 0 < length <= CHUNK + 65536
            and offset + length <= len(saved)
        )
        expected = count * (PAGE + INDEX.size)
        decoder = decompressobj()
        try:
            delta = decoder.decompress(saved[offset : offset + length], expected + 1)
        except ZlibError as exc:
            raise ValueError("invalid compressed checkpoint") from exc
        _need(
            len(delta) == expected
            and decoder.eof
            and not decoder.unused_data
            and not decoder.unconsumed_tail
        )
        offset += length
        last = -1
        for pos in range(0, expected, PAGE + INDEX.size):
            j = INDEX.unpack_from(delta, pos)[0]
            _need(last < j < pages)
            at = base + j * PAGE
            page = delta[pos + INDEX.size : pos + INDEX.size + PAGE]
            _need(parent[at : at + PAGE] != page)
            out[at : at + PAGE] = page
            last = j
    _need(offset == len(saved) and sha256(out).digest() == target)
    return bytes(out)
