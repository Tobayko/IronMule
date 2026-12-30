"""Private, read-only binding of MoE slices, paired CPU frames and rank-only controls."""

import hashlib
import json
import os
import stat
from collections import Counter
from struct import pack, unpack_from

import numpy as np

from ironmule._experience_store import sha

from . import dream_full238 as prior
from . import dream_glu242 as contract
from . import dream_route_data as weights
from . import dream_route_host as host
from .dream_match import need

OBSERVE = "9d485aa53f95e3abd66579e20505b9ba5656d8a0c2f811c976199530a4f4ac90"
FRAMES = ((44021, 0), (44117, 3))
WIDTHS = (589824, 589824, 720896)
N = 34
ROUTES = 208


def layout(directory):
    contract.directory(directory)
    table = {}
    pos = 0
    for _ in range(76):
        length = unpack_from("<Q", directory, pos)[0]
        pos += 8
        name = directory[pos : pos + length].decode()
        pos += length
        rank = unpack_from("<I", directory, pos)[0]
        pos += 4 + 8 * rank
        kind, offset = unpack_from("<IQ", directory, pos)
        pos += 12
        table[name] = (kind, weights.BASE + offset)
    for layer, offsets in enumerate(host.OFFSETS):
        for role, kind, address in zip(
            ("up", "gate", "down"), (12, 12, 13), offsets, strict=True
        ):
            need(
                table[f"blk.{layer}.ffn_{role}_exps.weight"] == (kind, address),
                "detached model offset",
            )
    return directory[:pos]


def private_frame(folder, row, seed, layer):
    path = folder / "study" / "routes" / "observe" / f"{seed}-2+14-0.bin"
    need(
        not path.is_symlink() and path.is_file() and path.stat().st_size == 66048,
        "private frame",
    )
    raw = path.read_bytes()
    need(sha(raw) == row["frame"], "frame digest")
    frame = raw[layer * 16512 : (layer + 1) * 16512]
    ids = np.frombuffer(frame, "<i4", 16).reshape(2, 8)
    prob = np.frombuffer(frame, "<f4", 16, 64).reshape(2, 8)
    x = np.frombuffer(frame, "<f4", 4096, 128).reshape(2, 2048)
    source = row["layers"][layer]
    need(
        ids.tolist() == source["ids"]
        and all(len(set(r)) == 8 for r in ids)
        and np.all((0 <= ids) & (ids < 256))
        and np.all(np.isfinite(x))
        and np.all(np.isfinite(prob) & (prob >= 0)),
        "frame layout",
    )
    for key, v in (("attn_post_norm", x), ("weights_norm", prob)):
        need([sha(r.tobytes()) for r in v] == source["stages"][key], "detached frame")
    return ids.flatten(), prob, x


def synthetic(tag, positions):
    # Stable for the same token across ranks. Occurrences are not independent.
    seed = b"chain246/mock/" + tag[0].encode() + bytes(tag[1:])
    blocks = [
        hashlib.shake_256(seed + pack("<I", d // 8)).digest(4096) for d in positions
    ]
    return np.frombuffer(b"".join(blocks), "<i2").astype("<f4").reshape(
        -1, 2048
    ) * np.float32(2**-15)


def prefill(ranks, proof):
    for tag, ids in prior.cases(ranks, proof):
        if tag[0] == "synthetic":
            continue
        counter = Counter(ids)
        expert = min(counter, key=lambda e: (-counter[e], e))
        positions = [i for i, v in enumerate(ids) if v == expert][:16]
        yield tag, expert, positions


def inputs(ranks, proof, folder):
    for tag, expert, pos in prefill(ranks, proof):
        yield tag, expert, pos, synthetic(tag, pos), None
    observe = folder / "observe.json"
    need(
        observe.is_file()
        and not observe.is_symlink()
        and observe.stat().st_size == 87432,
        "missing metadata",
    )
    raw = observe.read_bytes()
    need(sha(raw) == OBSERVE, "different V84 evidence")
    records = json.loads(raw)
    for seed, layer in FRAMES:
        matches = [
            r for r in records if (r["seed"], r["wave"], r["step"]) == (seed, "2+14", 0)
        ]
        need(len(matches) == 1, "unbound decode")
        ids, prob, x = private_frame(folder, matches[0], seed, layer)
        for expert in sorted(set(ids.tolist())):
            pos = np.flatnonzero(ids == expert)
            yield ("decode", seed, layer), expert, pos.tolist(), x[pos // 8], prob


def prepare(model, folder, ranks, proof, directory):
    descriptors = layout(directory)
    buf = bytearray(pack("<i", N))
    rows = []
    samples = []
    fd = os.open(model, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        start = os.fstat(fd)
        need(
            stat.S_ISREG(start.st_mode)
            and start.st_size == weights.SIZE
            and hashlib.file_digest(f, "sha256").hexdigest() == weights.EXCERPT
            and os.pread(fd, len(descriptors), 10943439) == descriptors,
            "unverified model excerpt",
        )
        for i, (tag, e, pos, x, prob) in enumerate(inputs(ranks, proof, folder)):
            layer = tag[-1]
            need(
                0 <= layer < 4
                and type(e) is int
                and 0 <= e < 256
                and pos == sorted(set(pos))
                and 1 <= len(pos) <= 16
                and x.shape == (len(pos), 2048),
                "packet geometry",
            )
            up, gate, down = host.OFFSETS[layer]
            bank = [
                os.pread(fd, width, offset + e * width)
                for width, offset in zip(WIDTHS, (gate, up, down), strict=True)
            ]
            need(tuple(map(len, bank)) == WIDTHS, "incomplete rows")
            buf += pack("<4i", i, layer, e, len(pos)) + x.tobytes() + b"".join(bank)
            rows.append(
                {
                    "tag": list(tag),
                    "expert": e,
                    "slots": pos,
                    "inputs": sha(x.tobytes()),
                    "weights": [sha(v) for v in bank],
                }
            )
            samples.append((bank, x, prob))
        final = os.fstat(fd)
        need(
            (start.st_mtime_ns, start.st_ctime_ns, start.st_size)
            == (final.st_mtime_ns, final.st_ctime_ns, final.st_size),
            "model changed during observation",
        )
    validate(rows, ranks, proof)
    need(len(buf) < 64 << 20, "excess private memory")
    return bytes(buf), rows, samples


def validate(rows, ranks, proof):
    expected = [(list(tag), expert, pos) for tag, expert, pos in prefill(ranks, proof)]
    need(
        type(rows) is list and len(rows) == N and len(expected) == 12,
        "incomplete selection",
    )
    known = {}
    for i, r in enumerate(rows):
        tag, e, pos = r["tag"], r["expert"], r["slots"]
        need(
            type(e) is int
            and 0 <= e < 256
            and pos == sorted(set(pos))
            and all(type(d) is int for d in pos)
            and len(r["weights"]) == 3
            and all(len(bytes.fromhex(v)) == 32 for v in [*r["weights"], r["inputs"]]),
            "bad binding",
        )
        need(
            known.setdefault((tag[-1], e), r["weights"]) == r["weights"],
            "inconsistent expert",
        )
        if i < 12:
            need(
                (tag, e, pos) == expected[i]
                and r["inputs"] == sha(synthetic(tag, pos).tobytes()),
                "foreign prefill",
            )
        else:
            need(
                tuple(tag) in (("decode", seed, l) for seed, l in FRAMES)
                and 1 <= len(pos) <= 2
                and len({d // 8 for d in pos}) == len(pos),
                "foreign frame",
            )
    for seed, layer in FRAMES:
        selected = [r for r in rows if r["tag"] == ["decode", seed, layer]]
        need(
            sorted(p for x in selected for p in x["slots"]) == list(range(16))
            and [x["expert"] for x in selected]
            == sorted({x["expert"] for x in selected}),
            "missing rank",
        )
    need(sum(len(r["slots"]) for r in rows) == ROUTES, "missing destination")
