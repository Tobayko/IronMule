"""Bind a complete unpadded reader screen to the actual compiled words.

Record the exact eight functions, including failures and aliases. The
positive host observer alone carries no evidence of instruction choice.
"""

from ironmule import expert_warp_packets as warp
from ironmule._experience_store import encode, sha

from . import dream_nibble517_image as original
from . import dream_sparse599_cuda as cu
from .dream_match import need

im = original.im
FLAGS = ("-b", "SM86", "-hex", "-ndf", "/obj")


def section(program):
    name = cu.symbol(program)
    return f".text._Z{len(name)}{name}ILi8EEvPKcS1_PKiS3_PK25ggml_cuda_mm_id_tile_specPfi11ggml_glu_opf"


def inventory(cube, ptx):
    need(
        type(cube) is type(ptx) is bytes
        and 0 < len(cube) <= 4 << 20
        and 0 < len(ptx) <= 16 << 20,
        "unbounded screen",
    )
    names = {section(a): a.key for a in warp.programs()}
    table = original.elf.attributes(cube)
    need(
        len(names) == len(table) == ptx.count(b".entry ") == 8
        and set(names) == set(table),
        "missing screen member",
    )
    records = {}
    for key, flags, index, words in im.device._sections(cube):
        if not key.startswith(".text."):
            continue
        need(
            key in names
            and flags & 4
            and 0 < len(words) <= 65536
            and not len(words) % 16,
            "wrong device entry or extent",
        )
        arm = names[key]
        sig = im.device.signature(cube, key[6:], [8] * 6 + [4] * 3)
        declaration = im.entry(ptx, key)
        attrs = table[key]
        need(
            arm not in records
            and sig["name"] == key[6:]
            and sig["code"] == sha(words)
            and 0 < sig["registers"] == attrs["registers"] == index >> 24 < 256
            and sig["extent"] == 60
            and sig["parameters"] == 9,
            "changed reader ABI or register count",
        )
        record = {
            **sig,
            **attrs,
            "unit": arm,
            "section": key,
            "bytes": len(words),
            "entry": sha(declaration),
        }
        records[arm] = (record, words, declaration)
    need(set(records) == set(names.values()), "missing body or repeated entry")
    return records


def representatives(images):
    order = [v.key for v in warp.programs()]
    need(type(images) is dict and set(images) == set(order), "incomplete census")
    unique = {}
    mapping = {}
    for k in order:
        meta, body, ptx = images[k]
        need(
            meta["unit"] == k
            and meta["code"] == sha(body)
            and meta["entry"] == sha(ptx),
            "wrong member receipt",
        )
        first = unique.setdefault(meta["code"], k)
        ref, original_body, _ = images[first]
        need(
            body == original_body
            and all(
                meta[key] == ref[key]
                for key in ("bytes", "registers", "stack", "frame")
            ),
            "inconsistent binary alias",
        )
        mapping[k] = first
    return mapping


def evidence(p, meta, raw, source, owner, receipt, receipt_hash):
    need(
        type(p) is warp.Program
        and type(meta) is type(owner) is type(receipt) is dict
        and type(source) is type(raw) is bytes
        and meta["unit"] == p.key
        and meta["section"] == section(p)
        and meta["entry"] == sha(source)
        and source.startswith(b".entry " + meta["section"][6:].encode() + b"(")
        and owner["unit"] in tuple(str(i) for i in range(8))
        and all(
            owner[k] == meta[k]
            for k in ("bytes", "code", "registers", "frame", "stack")
        )
        and owner["section"] == section(warp.programs()[int(owner["unit"])])
        and sha(encode(receipt)) == receipt_hash
        and receipt["image"] == owner
        and receipt["ticket"]["source"] == meta["code"]
        and receipt["ticket"]["proof"] == sha(encode(owner)),
        "different sparse source or instruction plan",
    )
    witness = receipt["step"]
    need(
        witness["tag"] == "sass602" + owner["unit"]
        and type(witness["elapsed_ns"]) is int
        and witness["elapsed_ns"] > 0
        and receipt["end"] > receipt["ticket"]["start"] + witness["elapsed_ns"]
        and witness["children"] == []
        and type(witness["status"]) is int
        and witness["status"] == 0
        and witness["stderr"] == sha(b"")
        and witness["stdout"] == sha(raw)
        and receipt["seal"] == sha(encode(witness)),
        "unverified sparse disassembly",
    )
    return original.listing(meta, raw)
