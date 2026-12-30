"""Tie the prespecified addressing ablation to the complete SM86 unit."""

import re

from ironmule._experience_store import encode, sha

from . import dream_tensor616_full as ancestor
from . import dream_tensor630_paths as paths
from . import dream_tensor631_cuda as coder
from .dream_match import need

im = ancestor.im
frozen = ancestor.frozen
section = ancestor.section
baseline = ancestor.baseline
CENSUS = "e0a40de5775bd05ed3afdf4ab41bec487d7967201edc3a8315904d0710d4e1db"
HISTORY = "551a391b31ee268e6a9d0186c9aa8e4cda52a8b6a1478bdb6f244c5d96bebcf3"
HEADER = "8148f988475843930b1974b19727633ce69c461c3f0e305ce1e4c637b1a90e0c"
BODY = "396f13172f6c1ee8dd6dd00d17eb0d3fd133d8958553ac5b455c1b8ddeff6ebd"
ENTRY = "0d6cedf9ee13457c87af63a1b71fcd9e540383abf1a744318657059d603406fe"
WORDS = "8b4f03e1aad6c208ff8518e3c785c83358f99d768987ec21704f8a6a948b200a"
SOURCE = ancestor.SOURCE
WINNER = "7"


def select(checked, history, decoded):
    need(
        sha(encode(checked) + b"\n") == CENSUS
        and sha(encode(history) + b"\n") == HISTORY
        and not any(
            checked[k] or history[k] for k in ("grant", "device", "eligible", "service")
        ),
        "foreign or promoted study",
    )
    records = checked["study"]
    report = history["report"]
    need(
        set(decoded) == set(records) and report["control"] == CENSUS,
        "stale observations",
    )
    costs = {
        k: paths.measure(decoded[k], row, history["prices"])
        for k, row in records.items()
    }
    ranked = paths.rank(costs, records)
    need(
        report["costs"] == costs
        and ranked == report["pool"] == list("7356124")
        and ranked[0] == WINNER,
        "different control or selection",
    )
    chosen = costs[WINNER]
    need(
        chosen["code"] == BODY
        and records[WINNER]["physical_words"] == WORDS
        and chosen["delta"] == {"pair": 0, "fold": 0, "single": -13}
        and all(history["paired"][k] == [6] * 4 for k in ("1", "2", "4")),
        "incorrect row ablation",
    )
    return coder.Variant(int(WINNER))


def verify(cube, ptx, action, screen, reference, parent):
    need(
        type(action) is coder.Variant
        and action.key == WINNER
        and type(cube) is type(ptx) is type(reference) is type(parent) is bytes
        and sha(reference) == frozen.FROZEN
        and sha(parent) == SOURCE,
        "unexpected full comparison",
    )
    targets = [
        k
        for k, _, _, _ in im.device._sections(reference)
        if k.startswith(".text._Z18im_words487_read03")
    ]
    need(len(targets) == 1, "missing reference")
    _, _, base, attributes = frozen._unit(reference, targets[0])
    incumbent, _, fallback, other = frozen._unit(parent, section("im_nibble516_x_pg3"))
    need(
        (incumbent["code"], incumbent["registers"]) == baseline.TARGETS["x_pg3"]
        and (fallback, other) == (base, attributes),
        "changed incumbent",
    )
    target = section(coder.symbol(action))
    slot, words, fallback, other = frozen._unit(cube, target)
    meta, asm, source = screen
    need(
        (fallback, other) == (base, attributes)
        and slot == {"code": BODY, "registers": 118, "bytes": 44160}
        and type(asm) is type(source) is bytes
        and words == asm
        and all(meta[k] == v for k, v in slot.items())
        and meta["section"] == target
        and meta["name"] == target[6:]
        and meta["unit"] == WINNER
        and meta["frame"] == meta["stack"] == 0
        and meta["flat_unit"]
        and meta["children"] == []
        and sha(source) == meta["entry"] == ENTRY,
        "foreign arithmetic or unit resources",
    )
    sig = im.device.signature(cube, target[6:], [8] * 6 + [4] * 3)
    need(
        sig["code"] == BODY
        and sig["parameters"] == meta["parameters"] == 9
        and sig["extent"] == meta["extent"] == 60,
        "changed ABI",
    )
    entries = ptx.split(b".entry ")
    need(
        len(entries) == 130
        and entries[1].startswith(target[6:].encode() + b"(")
        and sha(b".entry ".join(entries[2:])) == frozen.OTHERS,
        "changed PTX family",
    )
    declaration = im.entry(ptx, target)
    ids = set(re.findall(rb"\$L__BB([0-9]+)_", source))
    need(
        ids == {WINNER.encode()}
        and source.replace(b"$L__BB7_", b"$L__BB0_") == declaration,
        "changed compact declaration",
    )
    return sig | slot | {
        "unit": WINNER,
        "section": target,
        "unchanged": im.CONTROL,
        "specializations": 128,
        "other_sections": base,
        "entry": sha(declaration),
        "stack": 0,
        "frame": 0,
        "executed": False,
        "service": False,
        "eligible": False,
    }, declaration
