"""Verify the offline linking transcript, with an optional full private image replay."""

import json
import zlib

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_packet214_worker as monitor
from . import dream_witness_backend as build
from . import dream_witness_runtime as runtime
from .dream_match import need

TOOLS = {
    "nm": ["/usr/bin/nm", "-C", "/image"],
    "dynamic": ["/usr/bin/readelf", "-Wd", "/image"],
    "program": ["/usr/bin/readelf", "-Wl", "/image"],
}


def report(name, blob):
    stream = zlib.decompressobj()
    data = stream.decompress(blob, (8 << 20) + 1)
    need(
        stream.eof
        and not stream.unused_data
        and not stream.unconsumed_tail
        and 0 < len(data) <= 8 << 20
        and b"\0" not in data
        and name in TOOLS,
        "invalid inspection packet",
    )
    return data


def transcript(raw):
    def parse(name):
        return build.base.source.PARSE(raw[name + ".json"])

    inputs = {k: raw[k] for k in build.INPUTS}
    steps = build.plan(inputs)
    previous = parse("link129")
    legacy = parse("pack129")["objects"]
    begin = parse("begin254")
    end = parse("build254")
    hashes = end["objects"]
    launcher = raw["launch254.txt"]
    need(
        len(hashes) == len(set(hashes)) == len(legacy) == 150
        and all(DIGEST.fullmatch(k) for k in hashes)
        and previous["objects"] == legacy
        and {i for i in range(150) if hashes[i] != legacy[i]} == set(build.REPLACE)
        and begin["study"] == sha(raw["pre254.md"])
        and begin["launcher"] == sha(launcher)
        and begin["supervisor"]
        == sha(raw["direct251.py"])
        == build.previous.PINS["direct251.py"]
        and begin["commands"] == sha(encode(steps))
        and begin["toolchain"] == parse("staged")["toolchain"]
        and all(end[k] == v for k, v in begin.items())
        and end["device_execution"] is False
        and end["original"] == sha(raw["pack129.json"]),
        "changed translation units",
    )
    before = parse("beforelink")
    link = parse("afterlink")
    loader = parse("beforeloader")
    need(
        before["guard"] == sha(raw["direct254.py"])
        and before["components"] == hashes
        and before["inputs"] == build.base.LINK_INPUTS
        and before["args"] == build.command(inputs)
        and link["image"] == runtime.IMAGE == loader["image"]
        and link["size"] == 70130592
        and loader["command"] == runtime.loader_command(),
        "link mismatch",
    )
    commands = [
        ["/usr/bin/python3", "-I", "-B", "-c", launcher.decode(), json.dumps(arg)]
        for name in build.REPLACE.values()
        for arg in steps[name]
    ]
    need(len(end["stages"]) == len(commands) == 16, "incomplete translation")
    events = [
        ("unit" + str(i), args, s, b"")
        for i, (args, s) in enumerate(zip(commands, end["stages"], strict=True))
    ]
    events.append(("link", before["args"], link["stage"], b""))
    results = {name: report(name, raw[name + ".z"]) for name in TOOLS}
    events.extend(
        (name, args, parse(name), results[name]) for name, args in TOOLS.items()
    )
    events.append(("loader", loader["command"], parse("loaded"), raw["raw255.txt"]))
    monitors = parse("monitors256")
    need(
        set(monitors) == {t[0] for t in events}
        and len({t[2]["monitor"] for t in events}) == len(events),
        "worker reuse",
    )
    for tag, args, stage, data in events:
        packet = monitors[tag].encode()
        monitor.validate(packet, stage["status"], stage["children"])
        need(
            stage["tag"] == tag
            and stage["argv"] == sha(encode(args))
            and stage["monitor"] == sha(packet)
            and stage["stderr"] == sha(b"")
            and stage["stdout"] == sha(data)
            and type(stage["elapsed_ns"]) is int
            and 0 < stage["elapsed_ns"] < 121_000_000_000,
            "unbound step",
        )
    symbols = build.symbols(results["nm"].decode())
    inspection = parse("image255")
    need(
        all(inspection[k] == v for k, v in symbols.items())
        and inspection["dependencies"]
        == build.base.dependencies(results["dynamic"].decode())
        and all(inspection[k] is True for k in ("nx", "relro", "bind_now")),
        "incomplete link",
    )
    payload = parse("payload254")
    need(
        payload["count"] == 150
        and payload["bytes"] == inspection["readonly_device_bytes"] == 43684512
        and set(payload["selected"]) == set(build.REPLACE.values()),
        "changed image extent",
    )
    for i, name in build.REPLACE.items():
        device = payload["selected"][name]
        need(
            device["position"] == i
            and device["cubin"]
            == parse("cuda250")["artifacts"][name + "/" + name + ".sm_86.cubin"]
            and 0
            <= device["offset"]
            < device["offset"] + device["length"]
            <= payload["bytes"],
            "changed cubin",
        )
    abi = runtime.offline(raw["raw255.txt"])
    need(
        abi == parse("abi255")
        and abi["reader"] == loader["reader"]
        and abi["checker"] == loader["loader"],
        "checker changed",
    )
    return {
        "build": link["image"],
        "device_payload": payload["sha256"],
        "objects": len(hashes),
        "slots": symbols["slots"],
        "functions": len(symbols["exports"]),
        "dependencies": len(abi["verification"]["dependencies"]),
        "invalid_calls": abi["verification"]["inactive_rejections"],
        "foreign": len(abi["verification"]["rejected"]),
        "isolated_steps": len(events),
        "process_ns": sum(x[2]["elapsed_ns"] for x in events),
        "compile_ns": sum(t["elapsed_ns"] for t in end["stages"]),
        "link_ns": link["stage"]["elapsed_ns"],
        "loader_ns": parse("loaded")["elapsed_ns"],
        "offline_only": True,
    }


def private_image(raw, image, objects):
    """Actual bytes required here, a receipt alone cannot pass."""
    need(sha(image) == runtime.IMAGE, "unexpected diagnostic image")
    records = transcript(raw)
    hashes = build.base.source.PARSE(raw["build254.json"])["objects"]
    inputs = {k: raw[k] for k in build.INPUTS}
    compiled = {
        name: build.base.source.pinned(objects[i], hashes[i], 24 << 20)
        for i, name in build.REPLACE.items()
    }
    need(build.objects(inputs, compiled) == hashes, "embedded image mismatch")
    payload = build.inspect_payload(image, objects, hashes)
    nm, dyn, pg = [report(k, raw[k + ".z"]).decode() for k in TOOLS]
    proof = {**build.symbols(nm), **build.protection(image, dyn, pg)}
    need(
        encode(payload) + b"\n" == raw["payload254.json"]
        and encode(proof) + b"\n" == raw["image255.json"],
        "different payload",
    )
    return records
