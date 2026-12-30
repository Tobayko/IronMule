"""Cross-check a Dream-selected paired Q4_K reader in the complete SM86 unit.

Use the frozen offline panel before looking at a full build. The check is
about program identity and ABI only. In particular it cannot grant permission
to reinterpret any resident tensor or to launch an unqualified image.
"""

from __future__ import annotations

import re

from ironmule._experience_store import encode, sha

from . import dream_nibble517_image as machine
from . import dream_occupancy646_full as parent
from . import dream_period702_cuda as builder
from . import dream_period702_decode as syntax
from . import dream_period703_panel as panel
from .dream_match import need

image = parent.parent
family = image.frozen
PRIOR = "b91281db863cf6bbee169e9930f30feea683eb130b3ca0e75a190d3cbf51b890"
PRIOR_PTX = "73f8ede4e7bee6a7688f593d2728fc7a1e2f797f81b7363e29ee98cb9759663b"
PRIOR_META = "af016b6c340284bcb72e4c205c82dbc0dfd33273a29a56972a52798103b031e3"
INSPECTION = "d3327564cab84e3951ec9f5733dbd49bd0927dc0195659fd8dfc1f1ee96bed61"
COMPACT = "6264b9df5222e9d47271b4fec65410c9cd0f1974d0a842d31f675210a884993d"
READER = "82b4763570418aaf2a1ef9ea8425efbddad8c8d5e1c46949e9812b5dcf25e3c3"
LISTING = "806f8e2d639a6b54dcacac83a925ab2767470717fdf1c65c0057020a280147bc"
CONTROL = "626d638bee26fc7f52c75eb6800f63c23a64829c70f08d12085437c6f1d362b8"


def select(inspection):
    need(sha(encode(inspection)) == INSPECTION, "new or incomplete search")
    verdict = panel.decide(inspection["models"], panel.KEYS)
    need(
        verdict == inspection["outcome"]
        and verdict["controls"] == [True, True]
        and verdict["next"] == "address_proof"
        and verdict["representatives"] == ["5", "4"]
        and verdict["performance"] is None
        and not verdict["hardware_maximum"]
        and not verdict["g2"],
        "invalid selection",
    )
    return builder.Variant(int(verdict["representatives"][0]))


def source(arm, reference, candidate):
    need(
        type(arm) is builder.Variant
        and arm.index == 5
        and type(reference) is type(candidate) is bytes
        and sha(reference) == builder.BASE
        and sha(candidate) == READER
        and builder.restore(arm, candidate.decode()).encode() == reference,
        "different generated reader",
    )
    actual = syntax.read(arm, candidate.decode())
    need(actual == syntax.examine(arm), "different weight addresses")
    return actual


def declaration(text, compact, target, key):
    """Only the compiler's function ordinal in basic-block labels may move."""
    need(
        type(text) is type(compact) is bytes
        and type(key) is str
        and key == "5"
        and target == image.section("im_columns702_5"),
        "wrong entry",
    )
    name = target[6:].encode()
    entries = text.split(b".entry ")
    need(
        len(entries) == 130
        and entries[1].startswith(name + b"(")
        and sha(b".entry ".join(entries[2:])) == family.OTHERS,
        "changed fallback PTX",
    )
    actual = image.im.entry(text, target)
    need(
        set(re.findall(rb"\$L__BB([0-9]+)_", compact)) == {key.encode()}
        and compact.replace(b"$L__BB5_", b"$L__BB0_") == actual,
        "different full and isolated PTX",
    )
    return actual


def verify(control, reference, receipt, cube, ptx, compact, entry, inspection):
    arm = select(inspection)
    verdict = inspection["models"][arm.key]
    need(
        type(control)
        is type(reference)
        is type(cube)
        is type(ptx)
        is type(entry)
        is bytes
        and sha(control) == PRIOR
        and sha(reference) == PRIOR_PTX
        and sha(encode(receipt)) == PRIOR_META
        and sha(encode(compact)) == COMPACT
        and sha(entry) == compact["entry"]
        and receipt["image"] == PRIOR
        and receipt["section"] == parent.SECTION
        and receipt["specializations"] == 128
        and receipt["code"] == panel.ORIGINAL,
        "foreign control or compact entry",
    )
    target = image.section(builder.symbol(arm))
    base, old, fallbacks, attributes = family._unit(control, parent.SECTION)
    record, words, others, current = family._unit(cube, target)
    need(
        base["code"] == panel.ORIGINAL
        and sha(old) == base["code"]
        and sha(words) == verdict["code"] == compact["code"]
        and record == base | {"code": verdict["code"]}
        and all(compact[k] == record[k] for k in record)
        and record["registers"] == 118
        and record["bytes"] == 44160
        and others == fallbacks == receipt["other_sections"]
        and current == attributes
        and compact["unit"] == arm.key
        and compact["section"] == target
        and compact["name"] == target[6:]
        and compact["flat_unit"]
        and compact["children"] == []
        and compact["stack"] == compact["frame"] == 0,
        "unexpected code, resources or sibling",
    )
    signature = image.im.device.signature(cube, target[6:], [8] * 6 + [4] * 3)
    need(
        signature["code"] == record["code"]
        and signature["image"] == sha(cube)
        and signature["parameters"]
        == compact["parameters"]
        == receipt["parameters"]
        == 9
        and signature["extent"] == compact["extent"] == receipt["extent"] == 60,
        "different calling convention",
    )
    decl = declaration(ptx, entry, target, arm.key)
    return (
        signature
        | record
        | {
            "unit": arm.key,
            "section": target,
            "stack": 0,
            "frame": 0,
            "specializations": 128,
            "other_sections": others,
            "parent": PRIOR_META,
            "program": arm.program.identity,
            "entry": sha(decl),
            "executed": False,
            "performance": None,
            **builder.DENY,
        },
        words,
        decl,
    )


def instructions(before, after, control, candidate, inspection):
    """Both the raw encoded words and the decoded semantic streams must match."""
    arm = select(inspection)
    selected = inspection["models"][arm.key]
    need(
        type(control) is type(candidate) is bytes
        and sha(control) == CONTROL
        and sha(candidate) == LISTING
        and sha(encode(before)) == PRIOR_META
        and after["unit"] == arm.key
        and after["program"] == arm.program.identity
        and after["parent"] == PRIOR_META
        and after["specializations"] == 128
        and after["other_sections"] == before["other_sections"]
        and after["code"] == selected["code"]
        and after["section"] == image.section(builder.symbol(arm))
        and after["performance"] is None
        and after["executed"] is False
        and all(after[k] is False for k in builder.DENY),
        "unbound disassembly",
    )
    original = machine.listing(before, control)
    changed = machine.listing(after, candidate)
    need(
        sha(encode(original)) == panel.STREAM
        and sha(encode(changed)) == selected["stream"]
        and len(original) == len(changed) == 2760,
        "wrong instruction stream",
    )
    return original, changed
