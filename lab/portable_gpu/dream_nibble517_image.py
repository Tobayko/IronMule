"""Independent SM86 symbol, argument and physical-word binding for the mask study."""

from ironmule._experience_store import encode, sha

from . import dream_lanes497_elf as elf
from . import dream_nibble516_cuda as maker
from .dream_match import need

im = elf.im


def section(a):
    name = maker.symbol(a)
    return f".text._Z{len(name)}{name}ILi8EEvPKcS1_PKiS3_PK25ggml_cuda_mm_id_tile_specPfi11ggml_glu_opf"


def inventory(cube, ptx, actions):
    need(
        type(cube) is type(ptx) is bytes
        and type(actions) is tuple
        and len(actions) == 8,
        "wrong bundle size",
    )
    names = {section(a): a for a in actions}
    table = elf.attributes(cube)
    need(
        len(names) == len(table) == ptx.count(b".entry ") == 8
        and set(names) == set(table),
        "entry inventory",
    )
    result = {}
    for key, _, _, body in im.device._sections(cube):
        if not key.startswith(".text."):
            continue
        a = names[key]
        sig = im.device.signature(cube, key[6:], [8] * 6 + [4] * 3)
        declaration = im.entry(ptx, key)
        meta = table[key]
        need(
            0 < len(body) <= 65536
            and len(body) % 16 == 0
            and sig["name"] == key[6:]
            and 0 < sig["registers"] == meta["registers"] < 256
            and sig["extent"] == 60
            and sig["parameters"] == 9
            and sig["code"] == sha(body)
            and a.key not in result,
            "wrong device signature, body or alias",
        )
        result[a.key] = (
            {
                **sig,
                **meta,
                "section": key,
                "unit": a.key,
                "bytes": len(body),
                "entry": sha(declaration),
            },
            body,
            declaration,
        )
    need(set(result) == {a.key for a in actions}, "incomplete image")
    return result


def listing(meta, stream):
    need(type(stream) is bytes and 0 < len(stream) <= 1 << 20, "unbounded listing")
    rows = stream.splitlines(keepends=True)
    n = meta["bytes"]
    need(
        type(n) is int
        and n % 16 == 0
        and 0 < n <= 65536
        and len(rows) == n // 8 + 1
        and rows[0] == im.machine.HEAD.encode() + b"\n"
        and all(
            64 <= len(s) == len(rows[1]) <= 160 and s.endswith(b"*/\n")
            for s in rows[1:]
        ),
        "truncated or extended listing",
    )
    return elf.short._extended(rows, meta)


def instructions(a, stream, meta, worker, pin, source):
    need(
        type(source) is dict
        and type(meta) is dict
        and meta["section"] == section(a)
        and meta["unit"] == a.key
        and all(
            meta[k] == source[k]
            for k in ("bytes", "code", "registers", "stack", "frame")
        )
        and type(worker) is dict
        and sha(encode(worker)) == pin
        and worker["stdout"] == sha(stream)
        and worker["stderr"] == sha(b"")
        and type(worker["status"]) is int
        and worker["status"] == 0
        and worker["children"] == []
        and worker["tag"] == "sass517" + source["unit"],
        "unbound machine words",
    )
    return listing(meta, stream)
