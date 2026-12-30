"""Regrade both live panels without copying the supervisor's private memory.

A trusted supervisor supplies the current study ID, final checkpoint and
ticket digest out of band. The worker must independently query the hardware.
This module can reject a proposed lab build. It never authorizes serving.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import generation_bundle, layout_lab
from . import profile_live_binding as binding
from . import profile_live_bridge as bridge
from . import profile_live_chain as chain
from . import profile_live_pair as paired
from . import profile_live_review as mixed
from . import profile_y_bridge as storage

require = paired.require
VERSION = "live-y-recheck-v1"
FIELDS = (
    "study",
    "tip",
    "device",
    "package",
    "j8_challenge",
    "j8_receipt",
    "j8_review",
    "j16_challenge",
    "j16_receipt",
    "j16_review",
)


def export(owner, tip):
    """Call on the supervisor after both reviews. Keep the signing keys local."""
    result = owner.replay(tip)
    require(result["isolated_pass"] is True, "incomplete isolated screen")
    rows, current = owner._check()
    require(len(rows) == 6 and current == tip, "stale supervisor review")
    pair = owner._followup(rows)
    j8 = pair.parent._load(3, rows[2]["id"])
    j16 = pair._load(3, rows[5]["id"])
    require(
        [x["id"] for x in j8 + j16] == [x["id"] for x in rows]
        and result["j8"] == rows[1]["receipt"]
        and result["j16"] == rows[4]["receipt"]
        and owner._check() == (rows, tip),
        "changed review chain",
    )
    return encode(
        dict(
            version=VERSION,
            study=owner.study,
            tip=tip,
            device=rows[0]["device"],
            package=rows[0]["package"],
            j8_challenge=j8[0]["payload"]["challenge"],
            j8_receipt=result["j8"],
            j8_review=rows[2]["id"],
            j16_challenge=j16[0]["payload"]["challenge"],
            j16_receipt=result["j16"],
            j16_review=rows[5]["id"],
            **paired.DENY,
        )
    )


def _read(raw, digest, study, tip, hardware):
    require(
        type(raw) is bytes and 0 < len(raw) < 2048 and sha(raw) == digest,
        "changed recheck ticket",
    )
    data = json.loads(raw)
    require(
        type(data) is dict
        and set(data) == {*FIELDS, "version", *paired.DENY}
        and raw == encode(data)
        and data["version"] == VERSION
        and data["g2"] is data["serving_authorized"] is False
        and data["study"] == study
        and data["tip"] == tip,
        "foreign or stale recheck",
    )
    mixed._distinct(*(data[k] for k in FIELDS), chain.PIN, paired.BUILD)
    require(type(hardware) is dict and hardware.get("arch") == "x86_64", "host")
    card = {k: v for k, v in hardware.items() if k != "arch"}
    mixed.panel.common._card(card, data["device"])
    return data, card


def _hosts(destination, root, spec, sizes, libraries):
    """Rebuild the scalar references from the pinned binaries, with CUDA hidden."""
    for size in sizes:
        case = spec["fixtures"][str(size)]
        frame = paired.frames.checked(root / f"{size}.bin", case["input"])
        for arm, details in spec["arms"].items():
            program = root / arm
            paired.frames.checked(program, details["binary"])
            raw = layout_lab._run(
                [program, "--host"],
                destination,
                payload=frame,
                libraries=libraries,
                timeout=90,
            )
            require(sha(raw) == case["host"], "host reference mismatch")
            if arm == "stock":
                storage._save(destination, f"{size}.host", raw)


def recheck(
    raw,
    *,
    digest,
    study,
    tip,
    hardware,
    bundle,
    worker,
    panel_zip,
    pair_zip,
    libraries=None,
):
    """Reconstruct and check a nomination on the measured host before any model test."""
    data, card = _read(raw, digest, study, tip, hardware)
    bundle, worker = Path(bundle).absolute(), Path(worker).absolute()
    require(sha(bridge.package(bundle, worker)) == data["package"], "different package")
    first = (mixed.PIN, study, data["j8_challenge"], data["device"])
    second = (
        chain.PIN,
        study,
        data["j8_review"],
        data["j8_receipt"],
        data["j16_challenge"],
        data["device"],
    )
    spec = mixed.panel.bound(bundle, *first)
    pair_spec = paired.bound(worker, *second)
    panel = generation_bundle._read(Path(panel_zip), 32 << 20)
    pair = generation_bundle._read(Path(pair_zip), 32 << 20)
    require(
        sha(panel) == data["j8_receipt"] and sha(pair) == data["j16_receipt"],
        "changed transfer",
    )
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        _hosts(folder, bundle, spec, mixed.panel.ROWS, libraries)
        j8 = mixed.panel.verify(
            panel,
            data["j8_receipt"],
            bundle,
            folder,
            pin=mixed.PIN,
            study=study,
            challenge=data["j8_challenge"],
            device=data["device"],
        )
        chain._ready(j8)
        require(encode(j8["hardware"]) == encode(card), "changed measured host")
        _hosts(folder, worker, pair_spec, (298,), libraries)
        j16 = paired.verify(
            pair,
            data["j16_receipt"],
            worker,
            folder,
            pins=second,
            hardware=card,
        )
        require(storage._passed(j16, paired.pair.MODE, 18), "paired veto")
    require(sha(bridge.package(bundle, worker)) == data["package"], "changed workers")
    return {
        "version": VERSION,
        "ticket": digest,
        "study": study,
        "tip": tip,
        "hardware": hardware.copy(),
        "header": binding.HEADER,
        "j8": data["j8_receipt"],
        "j16": data["j16_receipt"],
        "comparisons": [len(j8["comparisons"]), len(j16["comparisons"])],
        **paired.DENY,
    }


def probe(engine, tokenizer, *, candidate, expected):
    """Run one separate, disposable 55/26 correctness probe. Never rank these clocks."""
    from ironmule.ggml_binary import loaded_objects
    from ironmule_product.ggml_bridge import _cuda_image

    from . import profile_trial

    storage._digest(expected)

    def mapped():
        image, found = _cuda_image(engine)
        require(
            found
            and loaded_objects(engine.L.llama_cpp._lib).get("backend/CUDA") == expected,
            "wrong mapped CUDA image",
        )
        return image

    require(
        type(candidate) is bool
        and not engine._profile_short
        and not engine._profile_prefix
        and type(engine.profile_prefix_steps) is int
        and engine.profile_prefix_steps == 0
        and type(engine.profile_short_steps) is int
        and engine.profile_short_steps == 0,
        "used probe engine",
    )
    image = mapped()
    start = binding.snapshot(image, candidate=candidate)
    role = "candidate" if candidate else "control"
    if not candidate:
        answers = profile_trial._short_probe(engine, tokenizer, role, [])
        binding.snapshot(mapped(), candidate=False)
        require(engine.profile_prefix_steps == 0, "control used prefix")
        return {"role": role, "binary": expected, "answers": answers, **paired.DENY}

    engine.enable_profile_short()
    engine.enable_profile_prefix()
    previous = engine.observer
    samples = []

    def observe(decode, prompt, position, seconds):
        if prompt or len(samples) < 2:
            index = len(samples)
            require(
                index < 2
                and encode([decode, prompt, position])
                == encode(((0, 52, 0), (0, 29, 26))[index]),
                "unexpected prefix order",
            )
            samples.append(binding.snapshot(image, candidate=True))
        if previous is not None:
            previous(decode, prompt, position, seconds)

    engine.observer = observe
    try:
        answers = profile_trial._short_probe(engine, tokenizer, role, [])
        require(
            engine.observer is observe
            and len(samples) == 2
            and type(engine.profile_prefix_steps) is int
            and engine.profile_prefix_steps == 1,
            "missing prefix call",
        )
    finally:
        engine.observer = previous
    require(
        samples[-1] == binding.snapshot(mapped(), candidate=True), "extra submissions"
    )
    evidence = binding.check_prefix(start, *samples)
    return {
        "role": role,
        "binary": expected,
        "answers": answers,
        "snapshots": [start, *samples],
        "submissions": evidence,
        **paired.DENY,
    }
