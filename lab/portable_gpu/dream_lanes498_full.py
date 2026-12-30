"""Verify the two preselected SM86 entries against the complete V491 unit.

The full image includes internal division helpers inside other entry points.
Preserve those sections and all their attributes byte for byte. Only the
chosen function changes its register count in the global launch metadata.
"""

import struct

from ironmule._experience_store import encode, sha

from . import dream_lanes497_elf as elf
from .dream_match import need

im = elf.im
FROZEN = "208ff473836135df629a2af278185251ce86ac7fb2a6b88f7d1600eb3520bd23"
FAMILY = "3ba8ed7e79014f5d5c536a99974facfbf1e7496886f3365ae9d307aed2c2681a"
OTHERS = "07265bfb56d0038cfcb13d13c0909811679b40c792b710261e6fa52df9d8f073"
SURVIVORS = {
    "sgb": ("56b78c32ea1b25bdeb46035d90dec7b3692dc9acad69300143d1dfdfcab55f62", 120),
    "pgb": ("2e10dab3492fd6ee7ca0c558fddb0e3779e784fda574f1c179357ffac677d318", 123),
}


def _bound(cube, key, slot):
    """Check symbol, section, offset and size before reading global metadata."""
    origin = struct.unpack_from("<Q", cube, 40)[0]
    count, index = struct.unpack_from("<HH", cube, 60)
    sections = [
        elf.HEADER.unpack_from(cube, origin + i * elf.HEADER.size) for i in range(count)
    ]

    def payload(s):
        start, n = s[4:6]
        need(start + n <= len(cube), "overflow")
        return cube[start : start + n]

    tables = [s for s in sections if s[1] == 2]
    need(len(tables) == 1 and sections[index][1] == 3, "missing section index")
    sym = tables[0]
    need(
        sym[6] < count
        and sections[sym[6]][1] == 3
        and sym[9] == elf.SYMBOL.size
        and sym[5] % sym[9] == 0,
        "table",
    )
    words = payload(sections[sym[6]])
    names = payload(sections[index])
    symbols = list(elf.SYMBOL.iter_unpack(payload(sym)))
    need(0 < slot < len(symbols), "invalid symbol ordinal")
    at, kind, aux, idx, start, n = symbols[slot]
    need(0 < idx < count and (kind, aux, start) == (2, 16, 0), "unknown symbol")
    record = sections[idx]
    need(
        record[1] == 1
        and record[2] & 4
        and record[5] == n
        and record[7] & 0xFFFFFF == slot
        and elf._name(names, record[0]) == key == ".text." + elf._name(words, at)
        and [j for j, s in enumerate(symbols) if s[3] == idx and s[1] & 15 == 2]
        == [slot],
        "misbound reader",
    )


def _unit(cube, key):
    ordinary = {}
    other = {}
    body = {}
    selected = {}
    attrs = None
    seen = set()
    for name, flags, info, payload in im.device._sections(cube):
        need(name not in seen, "duplicate section")
        seen.add(name)
        if name == ".nv.info":
            need(len(payload) % elf.INFO.size == 0, "partial metadata")
            attrs = list(elf.INFO.iter_unpack(payload))
        elif name not in {
            key,
            ".nv.info." + key[6:],
            ".nv.constant0." + key[6:],
            ".debug_frame",
        }:
            ordinary[name] = [flags, info, sha(payload)]
        if name.startswith(".text."):
            need(
                flags & 4
                and len(payload) > 0
                and not len(payload) % 16
                and 0 < info >> 24 < 256,
                "invalid code",
            )
            record = {
                "registers": info >> 24,
                "bytes": len(payload),
                "code": sha(payload),
            }
            if key == name:
                body = payload
                selected = record
                _bound(cube, key, info & 0xFFFFFF)
            else:
                other[name] = record
    need(
        len(ordinary) == 386
        and len(seen) == 391
        and attrs is not None
        and len(attrs) == 467
        and type(body) is bytes
        and len(other) == 128
        and sha(encode(other)) == FAMILY,
        "changed fallback family",
    )
    routed = [k for k in other if k.startswith(im.prior.ROUTED)]
    need(len(routed) == 1, "unknown route")
    other["routed"] = other.pop(routed[0])
    need(
        sha(encode(other)) == im.CONTROL
        and im.prior.resources(cube) == other | {key: selected},
        "invalid inventory",
    )
    # Symbol 555 and this complete .nv.info ordering are bound by FROZEN.
    labels = [(a, b, c, v) for a, b, c, i, v in attrs if i == 555]
    need(
        len(labels) == 3
        and sorted(labels)
        == [(4, 17, 8, 0), (4, 18, 8, 0), (4, 47, 8, selected["registers"])],
        "stack or register drift",
    )
    need(attrs[0] == (4, 47, 8, 555, selected["registers"]), "unknown ordinal")
    return selected, body, sha(encode(ordinary)), attrs[1:]


def verify(cube, ptx, arm, screen, reference):
    need(
        type(cube) is type(ptx) is type(reference) is bytes
        and sha(reference) == FROZEN
        and type(arm) is str
        and arm in SURVIVORS,
        "unknown build",
    )
    program = elf.design.channels.corpus()[arm]
    target = elf.section(program)
    prior = [
        k
        for k, _, _, _ in im.device._sections(reference)
        if k.startswith(".text._Z18im_words487_read03")
    ]
    need(len(prior) == 1, "missing reference")
    _, _, base, attributes = _unit(reference, prior[0])
    meta, asm = screen
    chosen, body, fallback, rest = _unit(cube, target)
    need(
        fallback == base
        and rest == attributes
        and type(asm) is bytes
        and body == asm
        and (chosen["code"], chosen["registers"]) == SURVIVORS[arm]
        and all(meta[k] == v for k, v in chosen.items())
        and meta["section"] == target
        and meta["unit"] == arm
        and meta["frame"] == meta["stack"] == 0,
        "different isolated and full bodies",
    )
    sig = im.device.signature(cube, target[6:], [8] * 6 + [4] * 3)
    need(
        sig["code"] == chosen["code"]
        and sig["parameters"] == meta["parameters"] == 9
        and sig["extent"] == meta["extent"] == 60,
        "changed signature",
    )
    entries = ptx.split(b".entry ")
    need(
        len(entries) == 130
        and entries[1].startswith(target[6:].encode() + b"(")
        and sha(b".entry ".join(entries[2:])) == OTHERS,
        "changed PTX family",
    )
    declaration = im.entry(ptx, target)
    return sig | chosen | {
        "unit": arm,
        "section": target,
        "unchanged": im.CONTROL,
        "specializations": 128,
        "other_sections": base,
        "entry": sha(declaration),
        "stack": 0,
        "frame": 0,
        "executed": False,
        "service": False,
    }, declaration
