"""Bind the compact intervention to the whole SM86 family without issuing it."""

import re

from ironmule._experience_store import encode, sha

from . import dream_frontier583_full as baseline
from . import dream_lanes498_full as frozen
from . import dream_tensor615_order as coder
from .dream_match import need

im = frozen.im
CENSUS = "da9d034eb4d0066e9ae2928d98f1276ea1f8dfd05aa4bd08c895b1923dc8b36b"
HEADER = "35fa9b09a55c9db5b3f5b4ffaa15005c5a0aa361c858a8185d435b4cb042eeac"
BODY = "efa7c8af6a6e789b457569fd22b6a03be3c571117692ee3663198039f8efbca3"
ENTRY = "eef8a5aa555c0ba8fa8bcdd53602c993caa3c230c3568d4bd53bf12a8e8b01fa"
SOURCE = "53090b80bb07015a6f9aa5679b4cbedc8c78436eda221fbdbf48cdf4dcbc3a05"
WORDS = "ae7f0a58195f72e37acb4c3674f6e41d33a08187e5513290dc52702d44bda17f"
WINNER = "6"


def section(name):
    return f".text._Z{len(name)}{name}ILi8EEvPKcS1_PKiS3_PK25ggml_cuda_mm_id_tile_specPfi11ggml_glu_opf"


def rank(rows):
    need(type(rows) is dict and set(rows) == set("01234567"), "incomplete panel")
    pool = []
    for a in coder.arms():
        q = rows[a.key]
        need(
            type(q["preflight"]) is bool
            and q["preflight"]
            == (
                not q["resource_vetoes"]
                and not q["unreviewed"]
                and q["registers"] <= 118
                and all(not v["refusals"] for v in q["inherited"].values())
            )
            and all(q[k] is False for k in ("fully_checked", "service", "eligible")),
            "unearned preflight",
        )
        if q["preflight"]:
            fold = q["inherited"]["fold"]
            pool.append((-fold["timing"]["lead"], fold["sites"], a.src.width, a.key))
    return [v[-1] for v in sorted(pool)]


def select(checked):
    need(sha(encode(checked) + b"\n") == CENSUS, "unrecognized panel")
    result = rank(checked["study"])
    need(
        result == [WINNER]
        and not checked["device"]
        and not checked["eligible"]
        and not checked["service"]
        and not checked["grant"],
        "different selection",
    )
    v = checked["study"][WINNER]
    need(
        v["code"] == BODY
        and v["physical_words"] == WORDS
        and {k: (s["sites"], s["timing"]["lead"]) for k, s in v["inherited"].items()}
        == {"pair": (673, 24), "single": (673, 25), "fold": (512, 28)},
        "unverified schedule",
    )
    return coder.Schedule(int(WINNER))


def verify(cube, ptx, action, screen, reference, parent):
    need(
        type(action) is coder.Schedule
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
        and slot == {"code": BODY, "registers": 118, "bytes": 44544}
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
        and source.replace(b"$L__BB6_", b"$L__BB0_") == declaration,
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
