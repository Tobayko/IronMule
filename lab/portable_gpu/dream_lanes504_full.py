"""Require exact full builds of both separated reader schedules."""

from ironmule._experience_store import sha

from . import dream_lanes498_full as frozen
from . import dream_lanes503_cuda as mix
from .dream_match import need

im = frozen.im
FROZEN = frozen.FROZEN
TARGETS = {
    "sgc": ("1f1260daed6ea5da42f67044e49d7ef5ccbd36a9ab54c1d9255a9f82581dbc81", 121),
    "ec": ("dfcf8d7a4d6429888a6763b38fd96ff62ec8f3c3cb7eb55feba280a2c27dc060", 122),
}


def section(arm):
    need(type(arm) is str and arm in TARGETS, "unknown selection")
    if arm == mix.KEY:
        return mix.section()
    return mix.elf.section(mix.g.channels.corpus()[arm])


def verify(cube, ptx, arm, screen, reference):
    target = section(arm)
    need(
        type(cube) is type(ptx) is type(reference) is bytes
        and sha(reference) == FROZEN,
        "foreign control",
    )
    prior = [
        k
        for k, _, _, _ in im.device._sections(reference)
        if k.startswith(".text._Z18im_words487_read03")
    ]
    need(len(prior) == 1, "missing reference")
    _, _, base, attributes = frozen._unit(reference, prior[0])
    meta, asm = screen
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
        and sha(b".entry ".join(entries[2:])) == frozen.OTHERS,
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
