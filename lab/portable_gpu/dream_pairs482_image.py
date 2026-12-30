"""Bind two producing and six consuming units to real offline SM86 bytes."""

import struct
from collections import Counter

from ironmule import ablation_evidence as trials
from ironmule._experience_store import encode, sha

from . import dream_bank280 as machine
from . import dream_device284 as device
from . import dream_pairs480_cuda as gen
from . import dream_tail262 as prior
from .dream_match import need

BASE = "pj8x0"
HISTORICAL = "52144160dbaddba6ab71d54fd0cd1c0f8d87fe8f5f40ab35ef5bb7450e273b14"
CONTROL = "3950c8cb1baa0e81e7e301c793eff33a9e56172395a3a16bf8c153d8817966d5"
WRITER = (
    ".text._Z13mm_ids_helperILi8EEvPKiPiS2_P25ggml_cuda_mm_id_tile_speciii5uint3iibi"
)
ARMS = (BASE, *gen.WRITERS, *gen.ARMS)


def symbol(a):
    need(type(a) is str and a in ARMS, "unknown image")
    if a in gen.WRITERS:
        return WRITER
    name = gen.SYMBOL if a == BASE else gen.name(a)
    return f".text._Z{len(name)}{name}ILi8EEvPKcS1_PKiS3_PK25ggml_cuda_mm_id_tile_specPfi11ggml_glu_opf"


def entry(ptx, key):
    """Select the entire named PTX definition, respecting assembly blocks."""
    name = b".entry " + key[6:].encode("ascii") + b"("
    need(type(ptx) is bytes and ptx.count(name) == 1, "missing PTX entry")
    start = ptx.index(name)
    left = ptx.index(b"{", start)
    depth = 0
    for end in range(left, len(ptx)):
        depth += int(ptx[end] == 123) - int(ptx[end] == 125)
        if not depth:
            return ptx[start : end + 1]
    raise ValueError("truncated PTX body")


def _parameters(raw):
    """Including the 1-byte bool and 12-byte uint3 of the native helper."""
    i = 0
    params = []
    extents = []
    while i < len(raw):
        need(i + 4 <= len(raw), "short parameter")
        fmt, key, size = struct.unpack_from("<BBH", raw, i)
        i += 4
        if fmt == 4:
            need(i + size <= len(raw), "truncated kernel information")
            if key == 0x17:
                need(size == 12, "argument descriptor")
                zero, slot, at, flag = struct.unpack_from("<IHHI", raw, i)
                need(not zero and flag % 0x40000 == 0x1F000, "unknown argument")
                params.append((slot, at, flag >> 18))
            elif key == 0x0A:
                need(size == 8, "invalid parameter block")
                extents.append(struct.unpack_from("<HH", raw, i + 4))
            i += size
        elif fmt == 3 and key == 0x19:
            extents.append((352, size))
        else:
            need(fmt in (1, 2, 3), "invalid kernel metadata")
    widths = [8] * 4 + [4] * 3 + [12, 4, 4, 1, 4]
    offsets = [0, 8, 16, 24, 32, 36, 40, 44, 56, 60, 64, 68]
    need(
        extents == [(352, 72)] * 2
        and params[::-1] == [(i, offsets[i], v) for i, v in enumerate(widths)],
        "different producer ABI",
    )
    return {"parameters": len(params), "extent": 72, "info": sha(raw)}


def extract(a, cube, ptx):
    key = symbol(a)
    listing = entry(ptx, key)
    parts = {}
    target = None
    meta = None
    for name, flags, info, data in device._sections(cube):
        if name.startswith(".text."):
            need(
                name not in parts
                and flags & 4
                and len(data) > 0
                and len(data) % 16 == 0
                and 1 <= info >> 24 <= 255,
                "invalid section",
            )
            parts[name] = {
                "bytes": len(data),
                "code": sha(data),
                "registers": info >> 24,
            }
            if name == key:
                target = data
        if name == ".nv.info." + key[6:]:
            need(meta is None, "duplicate parameter list")
            meta = data
    need(
        meta is not None and target is not None and len(target) <= 65536,
        "missing target",
    )
    name = parts.pop(key)
    if a in gen.WRITERS:
        need(len(parts) == 7, "wrong routing image")
        parameters = _parameters(meta)
    else:
        need(
            len(parts) == 128
            and sha(encode(parts))
            == "3ba8ed7e79014f5d5c536a99974facfbf1e7496886f3365ae9d307aed2c2681a",
            "other MMQ path changed",
        )
        sig = device.signature(cube, key[6:], [8] * 6 + [4] * 3)
        need(
            sig["code"] == name["code"]
            and sig["extent"] == 60
            and sig["parameters"] == 9,
            "reader signature mismatch",
        )
        parameters = {k: sig[k] for k in ("parameters", "extent", "info")}
        # The historical ledger used the stable short key for a single
        # fully specified fallback symbol. Verify both inventories.
        routed = [x for x in parts if x.startswith(prior.ROUTED)]
        need(len(routed) == 1, "wrong fallback identity")
        parts["routed"] = parts.pop(routed[0])
        need(
            sha(encode(parts)) == CONTROL
            and prior.resources(cube) == parts | {key: name},
            "bad code image",
        )
    if a == BASE:
        need(sha(target) == HISTORICAL, "historical reader changed")
    result = {
        **name,
        **parameters,
        "section": key,
        "other": sha(encode(parts)),
        "unchanged": len(parts),
        "image": sha(cube),
        "entry": sha(listing),
        "unit": a,
    }
    return result, target, listing


def parse(stream, info):
    """Reconstruct every 128-bit instruction before using any listing."""
    need(type(stream) is bytes and 0 < len(stream) <= 2**20, "excessive disassembly")
    size = info["bytes"]
    need(
        info["section"] == symbol(info["unit"])
        and type(size) is int
        and 0 < size <= 65536
        and size % 16 == 0,
        "wrong target",
    )
    rows = stream.decode("ascii").splitlines(keepends=True)
    need(
        rows[0] == machine.HEAD + "\n" and len(rows) == 1 + size // 8,
        "missing instructions",
    )
    text = bytearray()
    code = []
    for low, high in zip(rows[1::2], rows[2::2], strict=True):
        need(
            64 <= len(low) == len(high) == len(rows[1]) <= 160
            and low.endswith("*/\n")
            and high.endswith("*/\n"),
            "noncanonical disassembly",
        )
        a = machine.ROW.fullmatch(low[:-1])
        b = machine.NEXT.fullmatch(high[:-1])
        need(a and b and int(a[1], 16) == len(text), "unbound instruction")
        text += struct.pack("<QQ", int(a[3], 16), int(b[1], 16))
        words = a[2].strip().split()
        pred = words.pop(0) if words[0].startswith("@") else ""
        op = words.pop(0)
        code.append((pred, op, " ".join(words).replace(".reuse", "").split(", ")))
    need(sha(bytes(text)) == info["code"], "instruction bytes differ")
    return code


def stats(info, code, listing):
    need(
        len(code) * 16 == info["bytes"] and sha(listing) == info["entry"],
        "wrong treatment",
    )
    counts = Counter(op for pred, op, _ in code if pred != "@!PT")
    return {
        "opcodes": dict(counts),
        "static_sites": len(code),
        "ptx_global_reads": listing.count(b"ld.global"),
        "ptx_local_ops": listing.count(b".local."),
        "local_or_call": [
            k for k in counts if k.split(".")[0] in {"LDL", "STL", "CALL"}
        ],
        "imma_sites": counts[machine.MMA],
        "barriers": counts[machine.BAR],
        "matrix_loads": counts[machine.LD],
        "async_sites": counts[machine.COPY],
        "registers": info["registers"],
        "code": info["code"],
    }


def contrast(programs):
    need(set(programs) == set(ARMS), "incomplete code comparison")
    need(
        programs["untagged"][0]["other"] == programs["tagged"][0]["other"],
        "unrelated producer changed",
    )

    def kernel(stage, a):
        info, body = programs[a]
        need(
            info["unit"] == a
            and info["section"] == symbol(a)
            and sha(body) == info["code"]
            and len(body) == info["bytes"],
            "different executable bytes",
        )
        return trials.Program(
            stage, body, encode([stage, info["extent"], info["parameters"], 86])
        )

    def chain(a):
        writer = "tagged" if a.startswith("t") else "untagged"
        return trials.Pipeline(a, (kernel("writer", writer), kernel("reader", a)))

    return trials.inspect(
        chain(BASE),
        tuple((chain(a + "p"), chain(a + "g")) for a in "awt"),
        stage="reader",
    )
