"""Private post-dispatch observer. Only scalar diagnostics and digests can leave."""

import hashlib
import os
import stat
from dataclasses import dataclass

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_chain246 as plan
from . import dream_chain248 as oracle
from . import dream_observe207 as old
from .dream_match import need

CATALOG = "9e0c9fd5d02fb54ddd30e88599fb191fc2d2c4ac6431ac4c53cb326a277388c6"
LANES = 4096
HEADER = 24
WORDS = (HEADER + 2560 + 576 + 294912 + LANES, HEADER + 2560 + 144 + 180224 + LANES)
EXTRA = 4 * sum(WORDS)


@dataclass(frozen=True)
class Route:
    layer: int
    row: int
    rank: int

    def coordinates(self, n):
        need(
            type(n) is int
            and 2 <= n <= 256
            and all(type(i) is int for i in (self.layer, self.row, self.rank))
            and 0 <= self.layer < 4
            and 0 <= self.row < n
            and 0 <= self.rank < 8,
            "unsupported J8 route",
        )
        return [self.layer, self.row, self.rank]


def catalog(model, directory):
    descriptors = plan.layout(directory)
    with os.fdopen(
        os.open(model, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
    ) as f:
        start = os.fstat(f.fileno())
        need(
            stat.S_ISREG(start.st_mode)
            and start.st_size == plan.weights.SIZE
            and hashlib.file_digest(f, "sha256").hexdigest() == plan.weights.EXCERPT
            and os.pread(f.fileno(), len(descriptors), 10943439) == descriptors,
            "unverified model excerpt",
        )
        receipts = bytearray()
        for up, gate, down in plan.host.OFFSETS:
            for expert in range(256):
                for width, base in zip(plan.WIDTHS, (gate, up, down), strict=True):
                    block = os.pread(f.fileno(), width, base + expert * width)
                    need(len(block) == width, "short expert weight slab")
                    receipts.extend(hashlib.sha256(block).digest())
        end = os.fstat(f.fileno())
        need(
            (start.st_mtime_ns, start.st_ctime_ns, start.st_size)
            == (end.st_mtime_ns, end.st_ctime_ns, end.st_size)
            and len(receipts) == 4 * 256 * 96,
            "changed source",
        )
    return bytes(receipts)


def extent(n, width, outputs):
    need(type(width) is int and width == 8 and type(n) is int and n <= 256, "J8 only")
    return (
        old.geometry(n, width, outputs)
        + 4 * old.dual.PROJECTIONS * old.dual.words(n, width)
        + EXTRA
    )


def _read(block, key, route, n, down, expert, compact):
    layer, row, rank = route.coordinates(n)
    slot = 2 * layer + int(down)
    a, b, weight = (512, 2048, 720896) if down else (2048, 512, 589824)
    count = WORDS[down]
    head = [
        0x494D00FA,
        1,
        slot,
        n,
        layer,
        row,
        rank,
        expert,
        compact,
        a,
        b,
        a // 128,
        count,
        weight // 4,
        8,
        row * 8 + rank,
    ]
    words = np.frombuffer(block, "<u4")
    need(
        len(words) == count
        and words[:16].tolist() == head
        and words[16:HEADER].tobytes() == bytes.fromhex(key),
        "crossed page or ticket",
    )
    need(
        np.array_equal(
            words[-LANES:], np.arange(LANES, dtype="<u4") + (0x5A000000 | slot << 16)
        ),
        "missing writer",
    )
    body = words[HEADER:-LANES]
    x = body[:a].view("<f4").reshape(1, a)
    result = body[a : a + b].view("<f4").reshape(1, b)
    need(np.isfinite(result).all() and np.isfinite(x).all(), "invalid endpoint")
    ds = body[a + b : a + b + (a // 128) * 36].view("u1").reshape(-1, 144)
    slabs = body[a + b + (a // 128) * 36 :].view("u1").reshape(-1, weight)
    need(len(slabs) == (1 if down else 2), "slab geometry")
    return x, result, ds, [s.tobytes() for s in slabs]


def _quant(x, ds):
    # The sum uses the scale before rounding to FP16. Recomputing it from
    # the stored half and the integer sum would give a different oracle.
    q, meta, packed = oracle.quantize(x)
    observed = ds[:, :16].copy().view("<u2").reshape(-1, 2)
    stored = meta.view("<u2").reshape(-1, 2)
    need(np.array_equal(ds[:, 16:], packed[0, :, 16:]), "signed Q8 mismatch")
    need(np.array_equal(observed[:, 0], stored[:, 0]), "DS4 scale mismatch")
    need(np.array_equal(observed[:, 1], stored[:, 1]), "DS4 sum mismatch")
    return (q, meta, packed), [
        sha(v.tobytes()) for v in (ds[:, 16:], observed[:, 0], observed[:, 1])
    ]


def private_pages(pages, key, route, n, picks, book):
    """Check selected read-only operands after the dispatch, never infer kernel internals."""
    need(
        type(route) is Route
        and old.frame.valid(key)
        and type(pages) is bytes
        and len(pages) == EXTRA
        and type(book) is bytes
        and sha(book) == CATALOG,
        "unbound pages",
    )
    layer, row, rank = route.coordinates(n)
    need(
        type(picks) is bytes
        and len(picks) == 8 * n
        and all(len(set(picks[i : i + 8])) == 8 for i in range(0, len(picks), 8)),
        "bad ranks",
    )
    pos = 8 * row + rank
    expert = picks[pos]
    # Stable expert order derived independently of either consumer's inverse.
    compact = sum(e < expert for e in picks) + picks[:pos].count(expert)
    end = 4 * WORDS[0]
    x, activation, first, (up, gate) = _read(
        pages[:end], key, route, n, False, expert, compact
    )
    current, y, second, (down,) = _read(
        pages[end:], key, route, n, True, expert, compact
    )
    need(current.tobytes() == activation.tobytes(), "activation replaced")
    index = 96 * (256 * layer + expert)
    digests = [sha(w) for w in (gate, up, down)]
    need("".join(digests) == book[index : index + 96].hex(), "foreign expert weights")
    _, left = _quant(x, first)
    data, right = _quant(current, second)
    # Compare the Down endpoint to both *host* models, report their residuals.
    # Neither a match nor a miss establishes the device instruction sequence.
    out = oracle.project(oracle.decode(down, 5), data)
    diff = [oracle.changes(out[..., j], y) for j in (0, 1)]
    return {
        "n": n,
        "route": [layer, row, rank],
        "expert": expert,
        "compact": compact,
        "weights": digests,
        "input": sha(x.tobytes()),
        "ds4": [left, right],
        "activation": sha(current.tobytes()),
        "down": sha(y.tobytes()),
        "down_bit_differences": diff,
    }


def inspect(packet, n, width, outputs, key, route, book):
    need(
        type(packet) is bytes
        and len(packet) == extent(n, width, outputs)
        and type(route) is Route,
        "incomplete witness",
    )
    route.coordinates(n)
    legacy = packet[:-EXTRA]
    old.compare(legacy, n, width, outputs, key)
    _, producer = old.split(legacy, n, width, outputs)
    ids = old.decode(producer, n, width, outputs, key)
    return private_pages(
        packet[-EXTRA:], key, route, n, ids[route.layer].tobytes(), book
    )


def bind(scope, route, n):
    need(
        type(scope) is old.frame.Scope
        and type(route) is Route
        and old.frame.valid(scope.challenge),
        "missing observer scope",
    )
    challenge = sha(
        encode(["witness250", scope.challenge, CATALOG, route.coordinates(n), n])
    )
    return old.frame.Scope(challenge, scope.device, scope.build, scope.track)
