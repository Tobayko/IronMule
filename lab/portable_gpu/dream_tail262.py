"""Audit the V260 SM86 image and a once-only CPU mapping exercise.

No PTX, CUBIN or host code is run by this verifier. The offline checks do
not establish runtime occupancy, actual traffic, accuracy or elapsed gains.
"""

import json
import re
import struct
import zlib
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_packet214_worker as monitor
from . import dream_tail259 as rules
from . import dream_tail260 as gen
from . import dream_tail261 as host
from . import lease_exposure
from .dream_match import need

STOCK = "5b659f028fdbbfe7aea3aa9f378f91e1dbb6a8c5d28c176afcd665645a3b8339"
IMAGE = "576bc608dac8e6c7e9eda9fcd950f742dee2e1a99cf78b727e9dec8119b540df"
ENTRY = "95d25b182f51f7bb0b415a04c075fe62885167cee75a735f399f43aa11078b1c"
ROUTED = ".text._Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EE"
NAMES = (
    b"mma.sync.",
    b"ld.global",
    b"ld.shared",
    b"st.shared",
    b"cp.async",
    b"st.global",
)
SCHEDULE = [
    [0, 29, 0, 37, 3, 0],
    [8, 0, 48, 0, 0, 0],
    [0, 0, 0, 0, 3, 0],
    [8, 0, 48, 0, 0, 0],
    [0, 0, 12, 0, 0, 12],
]


def expand(data):
    stream = zlib.decompressobj()
    raw = stream.decompress(data, (256 << 10) + 1)
    need(
        stream.eof
        and not stream.unused_data
        and not stream.unconsumed_tail
        and 0 < len(raw) <= 256 << 10
        and b"\0" not in raw,
        "bad source envelope",
    )
    return raw


def resources(cubin):
    """Check all device .text payloads and physical register metadata."""
    known = gen.compact.fixed.profile_mmq._code(cubin, 8)
    (base,) = struct.unpack_from("<Q", cubin, 40)
    step, count, string_index = struct.unpack_from("<HHH", cubin, 58)

    def header(i):
        return struct.unpack_from("<IIQQQQIIQQ", cubin, base + i * step)

    start, size = header(string_index)[4:6]
    names = cubin[start : start + size]
    result = {}
    for i in range(count):
        off, kind, flags, _, start, n, _, info, _, _ = header(i)
        name = names[off : names.index(b"\0", off)].decode("ascii")
        if not name.startswith(".text."):
            continue
        key = "routed" if name.startswith(ROUTED) else name
        regs = info >> 24
        need(
            key not in result
            and kind == 1
            and flags & 4
            and 0 < regs <= 255
            and n
            and n % 16 == 0
            and sha(cubin[start : start + n]) == known.get(key),
            "invalid machine code",
        )
        result[key] = {"registers": regs, "bytes": n, "code": known[key]}
    need(result.keys() == known.keys(), "incomplete image")
    return result


def compare(before, after):
    a = resources(before)
    b = resources(after)
    need(
        len(a) == 128
        and b.keys() - a.keys() == {gen.SYMBOL}
        and all(b.get(k) == v for k, v in a.items()),
        "changed existing kernel or wrong target",
    )
    need(sha(before) == STOCK and sha(after) == IMAGE, "unbound images")
    return {
        "stock": sha(before),
        "image": sha(after),
        "unchanged": len(a),
        "sections": sha(encode(a)),
        "baseline": a["routed"],
        "paired": b[gen.SYMBOL],
        "baseline_shared": 40992,
        "paired_shared": rules.lower()["shared"],
    }


def static(entry):
    """Check instruction ordering, including both halves and both X consumers."""
    need(
        entry.startswith(b".entry " + gen.SYMBOL[6:].encode() + b"(")
        and entry.count(b".entry") == 1
        and re.search(rb"\bred\.global\b", entry) is None
        and not any(s in entry for s in (b".local", b"trap", b"atom.")),
        "unrecognized PTX",
    )
    parts = entry.split(b"bar.sync")
    schedule = [[part.count(op) for op in NAMES] for part in parts]
    need(schedule == SCHEDULE, "wrong MMA or memory shape")
    for fragment in parts[::2][:2]:
        load = fragment.find(b"cp.async.cg.shared.global")
        commit = fragment.find(b"cp.async.commit_group;")
        wait = fragment.find(b"cp.async.wait_group 0;")
        need(
            0 <= load < commit < wait and b", 16, dead;" in fragment[load:commit],
            "missing masked transfer, commit or wait",
        )
    need(sha(entry) == ENTRY, "unbound PTX")
    return {
        "entry": ENTRY,
        "counts": schedule,
        "fields": [k.decode() for k in NAMES],
        "barriers": len(parts) - 1,
        "scope": "static_instructions_only",
    }


def steps(raw, events):
    reports = json.loads(raw["monitors262.json"])
    need(
        set(reports) == {k for k, *_ in events}
        and len(reports) == len(events)
        and len(set(reports.values())) == len(events),
        "worker reuse",
    )
    total = 0
    for name, args, record, out in events:
        packet = reports[name].encode()
        monitor.validate(packet, record["status"], record["children"])
        need(
            record["tag"] == name
            and record["argv"] == sha(encode(args))
            and record["monitor"] == sha(packet)
            and record["stderr"] == sha(b"")
            and record["stdout"] == sha(out)
            and type(record["elapsed_ns"]) is int
            and 0 < record["elapsed_ns"] < 121_000_000_000,
            "unbound worker",
        )
        total += record["elapsed_ns"]
    return total


def transcript(raw):
    def get(label):
        data = raw[label + ".json"]
        row = json.loads(data)
        need(encode(row) + b"\n" == data, "ambiguous or noncanonical record")
        return row

    account = get("lease258")
    review = lease_exposure.review(account["history"], account["cash"])
    need(
        encode(review) == encode(get("review258"))
        and not review["release_cents"]
        and not review["launch_authorized"],
        "unverified costs",
    )
    design = rules.plan(raw)
    need(encode(design) == encode(get("policy259")), "incorrect synthesis")
    code = gen.generate(expand(raw["stock260.z"]), design["lowering"])
    build = get("build260")
    start = get("begin260")
    recipe = get("steps260")
    device = get("resources262")
    launcher = raw["launch254.txt"]
    ptx = static(expand(raw["entry260.z"]))
    need(
        start["header"] == sha(code)
        and start["policy"] == sha(raw["policy259.json"])
        and start["launcher"] == sha(launcher)
        and start["supervisor"] == sha(raw["direct251.py"])
        and start["study"] == sha(raw["pre259.md"])
        and start["commands"] == sha(raw["steps260.json"])
        and build["device_execution"] is False
        and all(build[k] == v for k, v in start.items())
        and len(recipe) == len(build["stages"]) == 8
        and device["stock"] == STOCK
        and device["image"] == build["cubin"] == IMAGE
        and device["unchanged"] == 128
        and device["paired_shared"] == design["lowering"]["shared"]
        and device["baseline_shared"] == 40992
        and [device[k]["registers"] for k in ("baseline", "paired")] == [140, 163],
        "unverified translation",
    )
    events = [
        (
            "pass" + str(i),
            ["/usr/bin/python3", "-I", "-B", "-c", launcher.decode(), json.dumps(arg)],
            stage,
            b"",
        )
        for i, (arg, stage) in enumerate(zip(recipe, build["stages"], strict=True))
    ]
    state = get("begin261")
    compiled = get("built261")
    spent = get("spent261")
    actual = get("measured261")
    vectors, pages, expected = host.prepare(raw, IMAGE)
    need(
        # The exact temporary compiler input included one extra trailing newline.
        sha(Path(__file__).with_name("dream_tail261_host.cpp").read_bytes() + b"\n")
        == state["source"]
        and state["header"] == sha(gen.program(design["lowering"]).encode())
        and state["supervisor"] == start["supervisor"]
        and state["oracle"] == sha(raw["expected261.json"])
        and all(compiled[k] == v for k, v in state.items())
        and len(compiled["stages"]) == 3
        and "-fsanitize=undefined,bounds" in state["args"][0]
        and "-fno-sanitize-recover=all" in state["args"][0]
        and spent
        == {"image": compiled["binary"], "menu": sha(vectors), "expected": sha(pages)}
        and encode(expected) == encode(get("expected261"))
        and actual["length"] == len(pages)
        and actual["actual"] == sha(pages),
        "wrong host policy or result",
    )
    for i, (arg, stage) in enumerate(
        zip(state["args"], compiled["stages"] + [actual["stage"]], strict=True)
    ):
        events.append(("cpu" + str(i), arg, stage, pages if i == 3 else b""))
    total = steps(raw, events)
    groups = {}
    for group in ("equal", "mixed"):
        a, b = [expected["summaries"][group + "_" + k] for k in ("fit", "reserved")]
        groups[group] = {k: a[k] + b[k] for k in a}
    return {
        "resources": device,
        "ptx": ptx,
        "steps": len(events),
        "isolated_process_ns": total,
        "cases": expected["cases"],
        "bytes": expected["bytes"],
        "archive": groups,
        "output": actual["actual"],
        "unavailable_clock_labels": True,
        "device_time_ns": None,
        "eligible_for_adoption": False,
        "launch_authorized": False,
        "new_usd": 0,
    }
