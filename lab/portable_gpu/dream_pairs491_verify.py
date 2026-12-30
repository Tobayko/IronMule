"""Reproduce the selected reader and writer in unabridged CUDA units."""

from ironmule._experience_store import encode, sha

from . import dream_pairs487_image as audit
from .dream_match import need

im = audit.im


def verify(cube, ptx, arm, screen, reference):
    old_key = "tagged" if arm.startswith("write") else "tg"
    old = reference[old_key][0]
    meta, body, _ = screen
    need(
        meta["unit"] == arm
        and meta["section"] == audit.symbol(arm)
        and sha(body) == meta["code"]
        and old["unit"] == old_key,
        "different compiler screen",
    )
    writing = old_key == "tagged"
    target = im.WRITER if writing else meta["section"]
    entry = im.entry(ptx, target)
    need(ptx.count(b".entry ") == old["unchanged"] + 1, "missing specialization")
    parts = {}
    raw = None
    for name, flags, info, data in im.device._sections(cube):
        if not name.startswith(".text."):
            continue
        need(
            name not in parts
            and flags & 4
            and len(data) > 0
            and len(data) % 16 == 0
            and 0 < info >> 24 < 256,
            "invalid code section",
        )
        parts[name] = {"registers": info >> 24, "bytes": len(data), "code": sha(data)}
        if name == target:
            raw = data
    need(raw == body and target in parts, "screen differs from complete binary")
    main = parts.pop(target)
    need(
        all(x == meta[k] for k, x in main.items()) and len(parts) == old["unchanged"],
        "different resources",
    )
    if writing:
        report, data, definition = im.extract("tagged", cube, ptx)
        need(
            data == body and definition == entry and len(parts) == 7,
            "wrong writer specialization",
        )
        sig = report
    else:
        routed = [k for k in parts if k.startswith(im.prior.ROUTED)]
        need(
            len(parts) == 128
            and len(routed) == 1
            and sha(encode(parts))
            == "3ba8ed7e79014f5d5c536a99974facfbf1e7496886f3365ae9d307aed2c2681a",
            "changed fallback body",
        )
        parts["routed"] = parts.pop(routed[0])
        need(im.prior.resources(cube) == parts | {target: main}, "wrong native family")
        sig = im.device.signature(cube, target[6:], [8] * 6 + [4] * 3)
    need(
        sha(encode(parts)) == old["other"]
        and sig["parameters"] == old["parameters"] == meta["parameters"]
        and sig["extent"] == old["extent"] == meta["extent"],
        "different interface",
    )
    return main | {
        "image": sha(cube),
        "unit": arm,
        "section": target,
        "entry": sha(entry),
        "specializations": len(parts),
        "unchanged": sha(encode(parts)),
        "parameters": sig["parameters"],
        "extent": sig["extent"],
        "info": sig["info"],
        "same_body": True,
        "executed": False,
        "service": False,
    }, entry
