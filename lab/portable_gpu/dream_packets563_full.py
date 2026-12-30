"""Cross-check a precommitted structural survivor with the full device unit."""

import re

from ironmule._experience_store import sha

from . import dream_lanes498_full as frozen
from . import dream_nibble517_image as image
from .dream_match import need

im = frozen.im
FROZEN = frozen.FROZEN
WINNER = "0x_pg9"
TARGETS = {
    "x_pg9": ("a45b2c9aed5be09a2b1165fc22d78199b1ac8527781b3b6d9ec08ce87a87d36d", 120)
}
CENSUS = "ea818bcb218b2aa41dc8a5858cac9228b3436766223cc755261c8bcbd6064b01"
SELECTION = "7bfc16481a59ede7ba50606c8752474a30e2b6d8526968af09ca50597609a774"


def verify(cube, ptx, action, screen, reference):
    arm = action.key
    target = image.section(action)
    need(
        type(cube) is type(ptx) is type(reference) is bytes
        and sha(reference) == FROZEN
        and arm in TARGETS,
        "unrecognized structural selection",
    )
    prior = [
        k
        for k, _, _, _ in im.device._sections(reference)
        if k.startswith(".text._Z18im_words487_read03")
    ]
    need(len(prior) == 1, "missing reference")
    _, _, base, attributes = frozen._unit(reference, prior[0])
    meta, asm, source = screen
    chosen, body, fallback, rest = frozen._unit(cube, target)
    need(
        fallback == base
        and rest == attributes
        and type(asm) is bytes
        and body == asm
        and (chosen["code"], chosen["registers"]) == TARGETS[arm]
        and all(meta[k] == v for k, v in chosen.items())
        and meta["section"] == target
        and meta["unit"] == arm
        and meta["frame"] == meta["stack"] == 0
        and sha(source) == meta["entry"],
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
        and sha(b".entry ".join(entries[2:])) == frozen.OTHERS,
        "changed PTX family",
    )
    declaration = im.entry(ptx, target)
    # Account for the exact in-bundle ordinal, never any other spelling.
    ids = set(re.findall(rb"\$L__BB([0-9]+)_", source))
    need(
        len(ids) == 1 and ids <= {str(i).encode() for i in range(8)},
        "unknown block labels",
    )
    old = b"$L__BB" + next(iter(ids)) + b"_"
    need(source.replace(old, b"$L__BB0_") == declaration, "different full arithmetic")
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
