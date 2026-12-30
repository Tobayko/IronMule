"""Verify producer/consumer changes and unchanged helpers in a code screen."""

from . import dream_pairs483_image as verified
from . import dream_pairs487_cuda as code
from .dream_match import need

im = verified.im
sha, encode = code.sha, code.encode


def symbol(arm):
    name = code.name(arm)
    suffix = (
        im.WRITER.split("mm_ids_helper")[1]
        if arm.startswith("write") or arm in ("legacy", "tagged")
        else im.symbol("tg").split("im_pairs480_tg")[1]
    )
    return f".text._Z{len(name)}{name}{suffix}"


def inventory(unit, meta, cube, ptx, refs):
    """Match the entire reference family and all argument regions."""
    need(
        type(unit) is str and unit in code.UNITS and set(refs) == set(im.ARMS),
        "unknown unit",
    )
    writer = unit == "write"
    mapping = {symbol(a): a for a in meta["arms"]}
    expected = (
        ["legacy", "tagged"] + [f"write{i:02d}" for i in range(28)]
        if writer
        else list(code.CONTROLS)
        + [f"read{i + 14 * int(unit[-1]):02d}" for i in range(14)]
    )
    size = len(mapping) + 7 * int(writer)
    need(
        meta["arms"] == expected
        and len(mapping) == len(expected)
        and ptx.count(b".entry ") == size,
        "wrong binding",
    )
    parameters, bodies = {}, {}
    for key, flags, info, data in im.device._sections(cube):
        if key.startswith(".text."):
            need(
                key not in bodies
                and flags & 4
                and len(data) % 16 == 0
                and 0 < len(data) <= 65536
                and 0 < info >> 24 < 256,
                "invalid code section",
            )
            bodies[key] = (
                {"bytes": len(data), "code": sha(data), "registers": info >> 24},
                data,
            )
        if key.startswith(".nv.info."):
            name = ".text." + key[9:]
            need(name not in parameters, "duplicate parameter section")
            parameters[name] = data
    need(
        len(bodies) == size and set(mapping) <= set(bodies) <= set(parameters),
        "missing helper",
    )
    unchanged = {k: v[0] for k, v in bodies.items() if k not in mapping}
    if writer:
        need(
            len(unchanged) == 7
            and sha(encode(unchanged)) == refs["untagged"][0]["other"],
            "another writer changed",
        )
    result = {}
    for key, a in mapping.items():
        sig, raw = bodies[key]
        if writer:
            args = im._parameters(parameters[key])
        else:
            args = im.device.signature(cube, key[6:], [8] * 6 + [4] * 3)
            need(
                args["code"] == sig["code"]
                and args["registers"] == sig["registers"]
                and args["parameters"] == 9
                and args["extent"] == 60,
                "wrong consumer parameters",
            )
            args = {k: args[k] for k in ("parameters", "extent", "info")}
        old = "untagged" if a == "legacy" else a
        if old in im.ARMS:
            baseline, word = refs[old]
            need(
                baseline["unit"] == old
                and word == raw
                and all(sig[k] == baseline[k] for k in sig)
                and args["parameters"] == baseline["parameters"]
                and args["extent"] == baseline["extent"],
                "different historical machine code",
            )
        definition = im.entry(ptx, key)
        result[a] = (
            sig
            | args
            | {
                "unit": a,
                "section": key,
                "image": sha(cube),
                "entry": sha(definition),
                "scope": unit,
            },
            raw,
            definition,
        )
    return result


def instructions(stream, meta):
    n = meta["bytes"]
    need(
        type(stream) is bytes
        and 0 < len(stream) <= 1 << 20
        and type(n) is int
        and 0 < n <= 65536
        and n % 16 == 0
        and symbol(meta["unit"]) == meta["section"],
        "invalid asm",
    )
    rows = stream.splitlines(keepends=True)
    need(
        len(rows) == 1 + n // 8 and rows[0] == im.machine.HEAD.encode() + b"\n",
        "incomplete asm",
    )
    for low, high in zip(rows[1::2], rows[2::2], strict=True):
        need(
            64 <= len(low) == len(high) == len(rows[1]) <= 160
            and low.endswith(b"*/\n")
            and high.endswith(b"*/\n"),
            "noncanonical asm",
        )
    return verified._extended(rows, meta)
