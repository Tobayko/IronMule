"""Verify the sole phase-specific scale reader inside the full SM86 unit.

Compare unmodified siblings and metadata with the original build and
compare the selected instructions with the separately compiled probe.
A match establishes identity and leaves device eligibility unchanged.
"""

from __future__ import annotations

import re

from ironmule._experience_store import encode, sha

from .dream_match import need

HEADER = "9ce5f97e448e41dea1f510e6f6009259539e20c022703eb9f7213e3e2742060c"
META = "9472648c75077c12641952225d3a34bef66f8b3de60c5c7416e9de8e4126b049"
CODE = "18aa4c1ef5b7e2bb0a1864bbc718814edc59d7e4a8c6763a813cbae0c538c3b0"
STREAM = "dc658fe0a61bd9d4a43906cb28e1a80f85ae63afdc25e460216268fc15dc53c5"
LISTING = "9f4b334c579c4d2175de636b06c8cc63bc3e05d88ce6d9de2f3c4c17d801fff2"


def choose():
    from . import dream_scale_phase_report as report
    from . import dream_scale_phases as builder

    result = report.review(report.DATA.read_bytes())
    need(
        result["next_for_full_proof"] == ["2"]
        and builder.ORDER[0] == "2"
        and result["fewer_registers"]
        and all(result[k] is False for k in builder.DENY),
        "changed phase selection",
    )
    arm = builder.Variant(2)
    need(arm.masks == (0, 5, 2, 2, 1, 1), "different phase parameters")
    return arm


def source(arm, before, after):
    from . import dream_scale_phases as builder

    need(
        type(arm) is builder.Variant
        and arm.index == 2
        and type(before) is type(after) is bytes
        and sha(before) == builder.BASE
        and sha(after) == HEADER
        and builder.restore(arm, after.decode()).encode() == before,
        "different generated reader",
    )
    return arm.wire()


def _declaration(ptx, compact, target, previous):
    entries = ptx.split(b".entry ")
    need(
        len(entries) == 130
        and entries[1].startswith(target[6:].encode() + b"(")
        and sha(b".entry ".join(entries[2:])) == previous.family.OTHERS,
        "changed fallback PTX",
    )
    actual = previous.image.im.entry(ptx, target)
    need(
        set(re.findall(rb"\$L__BB([0-9]+)_", compact)) == {b"2"}
        and compact.replace(b"$L__BB2_", b"$L__BB0_") == actual,
        "non-equivalent probe PTX",
    )
    return actual


def verify(control, reference, receipt, cube, ptx, compact, entry):
    from . import dream_period718_full as prev
    from . import dream_scale_phases as builder

    arm = choose()
    need(
        all(type(buf) is bytes for buf in (control, reference, cube, ptx, entry))
        and sha(control) == receipt["image"] == prev.PRIOR
        and sha(reference) == prev.PRIOR_PTX
        and sha(encode(receipt)) == prev.PRIOR_META
        and sha(encode(compact)) == META
        and sha(entry) == compact["entry"]
        and receipt["section"] == prev.parent.SECTION
        and receipt["specializations"] == 128
        and receipt["code"] == prev.panel.ORIGINAL,
        "foreign baseline or phase probe",
    )
    target = prev.image.section(builder.symbol(arm))
    base, old, fallbacks, attributes = prev.family._unit(control, prev.parent.SECTION)
    record, words, others, current = prev.family._unit(cube, target)
    need(
        sha(old) == base["code"] == prev.panel.ORIGINAL
        and sha(words) == compact["code"] == CODE
        and record == base | {"code": CODE, "bytes": 44032}
        and base["bytes"] == 44160
        and all(compact[k] == record[k] for k in record)
        and record["registers"] == 118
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
    signature = prev.image.im.device.signature(cube, target[6:], [8] * 6 + [4] * 3)
    need(
        signature["code"] == CODE
        and signature["image"] == sha(cube)
        and signature["parameters"]
        == compact["parameters"]
        == receipt["parameters"]
        == 9
        and signature["extent"] == compact["extent"] == receipt["extent"] == 60,
        "changed calling convention",
    )
    declaration = _declaration(ptx, entry, target, prev)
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
            "parent": prev.PRIOR_META,
            "program": HEADER,
            "entry": sha(declaration),
            "executed": False,
            "performance": None,
            **builder.DENY,
        },
        words,
        declaration,
    )


def instructions(before, after, control, candidate):
    from . import dream_period718_full as prev
    from . import dream_scale_phases as builder

    need(
        type(control) is type(candidate) is bytes
        and sha(control) == prev.CONTROL
        and sha(candidate) == LISTING
        and sha(encode(before)) == prev.PRIOR_META
        and after["unit"] == "2"
        and after["program"] == HEADER
        and after["parent"] == prev.PRIOR_META
        and after["specializations"] == 128
        and after["other_sections"] == before["other_sections"]
        and after["code"] == CODE
        and after["section"] == prev.image.section("im_columns795_2")
        and after["performance"] is None
        and after["executed"] is False
        and all(after[k] is False for k in builder.DENY),
        "unbound disassembly",
    )
    original = prev.machine.listing(before, control)
    changed = prev.machine.listing(after, candidate)
    need(
        sha(encode(original)) == prev.panel.STREAM
        and sha(encode(changed)) == STREAM
        and len(original) == 2760
        and len(changed) == 2752,
        "different lowered instructions",
    )
    return original, changed
