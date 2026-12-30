"""One private CPU diagnostic across all archived J8 assignments and new rank maps.

No model is loaded. Each case takes a predetermined 16-row strip from both
Q4_K banks and uses reproducible, synthetic activations for every token.
"""

import hashlib
import os
import stat
from struct import pack

import numpy as np

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_chain246 as weights
from . import dream_chain248 as oracle
from . import dream_tail259 as rules
from .dream_match import need

ROWS = 16
WIDTH = ROWS * 2
LAYERS = 3
GROUPS = 64
SLICE = ROWS * 8 * 144
LENGTHS = (13, 29, 43, 59, 73, 97, 111, 127, 149, 173, 201, 239)
COUNT = 60
SEED = "050e9f965bfcf4e07332b7b0c8644c20a7b4a46911dcdb4ff33b4ea9030435c6"


def challenge(n, index):
    """Sparse, shifted, and hot rank distributions. No claim about arrival timing."""
    need(
        type(index) is int and 0 <= index < len(LENGTHS) and n == LENGTHS[index],
        "unplanned shape",
    )
    seed = hashlib.shake_256(bytes.fromhex(SEED) + b"map" + bytes([n])).digest(24)
    kind = ("stripe", "shift", "hot")[index % 3]
    split = 1 + int.from_bytes(seed[:2], "little") % (n - 1)

    def row(i):
        if kind == "stripe":
            first = seed[2] + 8 * i
        elif kind == "hot":
            first = seed[3] + (i // (n // 4 + 1)) * 3
        else:
            first = seed[4] + i // 2 if i < split else seed[5] + 13 * i
        return bytes((first + j * 17) & 255 for j in range(8))

    return kind, b"".join(row(i) for i in range(n))


def cases(raw):
    for held in (False, True):
        for tag, ids in rules.inputs(raw, held=held):
            yield tag, "reserved" if held else "fit", int(tag[-1]), ids
    for i, n in enumerate(LENGTHS):
        kind, ids = challenge(n, i)
        yield f"{kind}-{n}", "synthetic", (i // 3 + i % 3) % LAYERS, ids


def row_start(layer):
    need(type(layer) is int and 0 <= layer < LAYERS, "foreign layer")
    return (bytes.fromhex(SEED)[layer] % (512 // ROWS)) * ROWS


def extract(path, directory):
    """Only copy the selected rows. Header, extent, digest and inode stay bound."""
    descriptors = weights.layout(directory)
    content = bytearray()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        first = os.fstat(fd)
        need(
            stat.S_ISREG(first.st_mode)
            and first.st_size == weights.weights.SIZE
            and hashlib.file_digest(f, "sha256").hexdigest() == weights.weights.EXCERPT
            and os.pread(fd, len(descriptors), 10943439) == descriptors,
            "detached GGUF",
        )
        for layer in range(LAYERS):
            up, gate, _ = weights.host.OFFSETS[layer]
            offset = row_start(layer) * 8 * 144
            for expert in range(256):
                for start in (gate, up):
                    block = os.pread(fd, SLICE, start + expert * 589824 + offset)
                    need(len(block) == SLICE, "partial weight bank")
                    content += block
        last = os.fstat(fd)
        need(
            first.st_ino == last.st_ino
            and first.st_mtime_ns == last.st_mtime_ns
            and first.st_ctime_ns == last.st_ctime_ns
            and first.st_size == last.st_size,
            "GGUF changed",
        )
    return bytes(content)


def decode(banks):
    """The V248 decoder acts on contiguous rows, with no row-to-row state."""
    need(
        type(banks) is bytes and len(banks) == LAYERS * 256 * 2 * SLICE,
        "bad matrix strips",
    )
    parts = [
        oracle.decode(banks[i : i + 589824], 4) for i in range(0, len(banks), 589824)
    ]
    return tuple(
        np.concatenate(vals, axis=0).reshape(LAYERS, 256, WIDTH, *vals[0].shape[1:])
        for vals in zip(*parts, strict=True)
    )


def activation(tag, n):
    need(type(n) is int and 2 <= n <= 256, "bad column count")
    seed = bytes.fromhex(SEED) + b"activation" + tag.encode("ascii")
    x = np.frombuffer(hashlib.shake_256(seed).digest(n * 4096), "<i2").reshape(n, 2048)
    return oracle.quantize(x.astype("<f4") * np.float32(2**-15))


def reference(bank, y, ids):
    """Compute each destination directly. Independent of compact ordering and grouping."""
    q, d, m = bank
    values, meta, _ = y
    labels = np.frombuffer(ids, "u1")
    need(
        q.shape == (256, WIDTH, GROUPS, 32)
        and d.shape == m.shape == (256, WIDTH, GROUPS)
        and (len(labels), GROUPS, 32) == (len(values) * 8, *values.shape[1:]),
        "oracle layout",
    )
    result = np.empty((len(labels), WIDTH), dtype="<f4")
    for start in range(0, len(labels), 128):
        experts = labels[start : start + 128]
        tokens = np.arange(start, start + len(experts)) // 8
        dot = np.einsum(
            "srgt,sgt->srg", q[experts], values[tokens], dtype=np.int32, casting="safe"
        )
        need(np.max(np.abs(dot)) <= 32 * 15 * 127, "Q4 dot out of range")
        coeff = meta[tokens].astype("<f4")
        terms = (d[experts] * coeff[:, None, :, 0]) * dot.astype("<f4")
        bias = m[experts] * coeff[:, None, :, 1]
        acc = np.zeros(dot.shape[:2], dtype="<f4")
        for k in range(GROUPS):
            acc += terms[:, :, k]
            acc += bias[:, :, k]
        result[start : start + len(experts)] = acc
    need(np.all(np.isfinite(result)), "nonfinite control")
    return result


def describe(raw):
    rows = []
    for tag, split, layer, ids in cases(raw):
        _, _, info = rules.oracle(ids)
        rows.append(
            {
                "tag": tag,
                "set": split,
                "layer": layer,
                "tokens": len(ids) // 8,
                "ids": sha(ids),
                "tiles": info["active"],
                "pairs": info["pairs"],
            }
        )
    need(
        len(rows)
        == COUNT
        == len({r["ids"] for r in rows})
        == len({r["tag"] for r in rows}),
        "panel alias",
    )
    return rows


def prepare(raw, path):
    rows = describe(raw)
    banks = extract(path, raw["directory.bin"])
    decoded = decode(banks)
    payload = bytearray(pack("<4i", 263, COUNT, WIDTH, LAYERS) + banks)
    for i, (tag, _, layer, ids) in enumerate(cases(raw)):
        n = len(ids) // 8
        bank = tuple(v[layer] for v in decoded)
        y = activation(tag, n)
        result = reference(bank, y, ids)
        # Compare an expert at a different rank in each panel to V248's two-mode reference.
        pos = (i * 17 + 3) % len(ids)
        e = ids[pos]
        control = oracle.project(
            tuple(v[e] for v in bank), tuple(v[pos // 8 : pos // 8 + 1] for v in y)
        )
        need(
            control[0, :, 0].tobytes() == result[pos].tobytes(),
            "split contract changed",
        )
        packed = y[2].tobytes()
        need(len(packed) == n * 16 * 144, "DS4 extent")
        rows[i].update(ds4=sha(packed), outputs=sha(result.tobytes()), crosscheck=pos)
        payload += pack("<3i", i, layer, n) + ids + packed
    book = {
        "study": 263,
        "source": sha(raw["ranks201.bin"]),
        "model": weights.weights.EXCERPT,
        "parent": SEED,
        "geometry": [row_start(i) for i in range(LAYERS)],
        "rows_per_projection": ROWS,
        "banks": sha(banks),
        "vectors": sha(payload),
        "bytes": len(payload),
        "panels": rows,
        "synthetic_activations": True,
        "model_invoked": False,
        "device_invoked": False,
        "permit": False,
    }
    validate(book, raw)
    return bytes(payload), book


def validate(book, raw):
    rows = describe(raw)
    template = {**book, "panels": rows}
    need(
        book["study"] == 263
        and book["source"] == sha(raw["ranks201.bin"])
        and book["model"] == weights.weights.EXCERPT
        and book["parent"] == SEED
        and book["geometry"] == [row_start(i) for i in range(LAYERS)]
        and book["rows_per_projection"] == ROWS
        and DIGEST.fullmatch(book["banks"])
        and DIGEST.fullmatch(book["vectors"])
        and book["bytes"]
        == 16
        + LAYERS * 256 * 2 * SLICE
        + sum(12 + r["tokens"] * (8 + 16 * 144) for r in rows)
        and book["synthetic_activations"] is True
        and book["model_invoked"] is book["device_invoked"] is book["permit"] is False
        and len(book["panels"]) == len(rows),
        "unexpected trial",
    )
    for i, row in enumerate(rows):
        n = row["tokens"]
        digest = book["panels"][i]["outputs"]
        need(type(digest) is str and DIGEST.fullmatch(digest), "invalid output hash")
        row.update(
            ds4=sha(activation(row["tag"], n)[2].tobytes()),
            outputs=digest,
            crosscheck=(i * 17 + 3) % (n * 8),
        )
    need(encode(template) == encode(book), "damaged panel")
