"""Reconstruct the physical counter evidence without serializing model values.

The redacted trace cannot reproduce a private answer. Its digest is tied to
the pre-registered CPU reference and the trusted, complete original receipt.
"""

import json
import re
import zlib
from collections import Counter
from dataclasses import dataclass

from ironmule._experience_store import encode, sha

from . import dream_pairs493_data as data
from . import dream_pairs493_ir as ir
from . import dream_pairs493_profile as stat
from . import dream_pairs493_trace as trace
from .dream_match import need


def same(x, y):
    need(encode(x) == encode(y), "different counter proof")


def get(raw, k):
    b = raw[k + ".json"]
    obj = json.loads(b)
    need(encode(obj) + b"\n" == b, "noncanonical evidence")
    return obj


def unpack(b, limit=8 << 20):
    need(
        type(b) is bytes
        and 0 < len(b) < 2 << 20
        and type(limit) is int
        and 0 < limit <= 8 << 20,
        "invalid packed record",
    )
    try:
        stream = zlib.decompressobj()
        result = stream.decompress(b, limit + 1)
    except zlib.error as exc:
        raise ValueError("unreadable counter") from exc
    need(
        stream.eof
        and not stream.unused_data
        and not stream.unconsumed_tail
        and 0 < len(result) <= limit,
        "counter size",
    )
    return result


def digest(s):
    return type(s) is str and re.fullmatch(r"[a-f0-9]{64}", s) is not None


@dataclass(frozen=True)
class Shape:
    width: int
    legacy: bool


def shape(sample):
    g = sample["graph"]
    layer = sample["layer"]
    n = sample["n"]
    width = sample["width"]
    mode = sample["mode"]
    need(
        all(type(v) is int for v in (g, layer, n, width))
        and 2 <= n <= 256
        and 0 <= width <= min(n, 16)
        and mode in (["single", "legacy"] if width <= 8 else ["pair"])
        and digest(sample["header"])
        and (
            g == -1
            and layer in (0, 1)
            or 0 <= g < len(data.direct.SIZES)
            and data.direct.SIZES[g] == n
            and 0 <= layer < 3
            and mode != "legacy"
        ),
        "bad shape",
    )
    return Shape(width, mode == "legacy")


def replay_case(page, sample, block):
    spec = shape(sample)
    count = 16 if spec.width > 8 else 8
    stride = trace.size(page)
    need(len(block) == count * stride, "missing blocks")
    counters = [Counter() for _ in range(4)]
    flags = 0
    for i in range(count):
        result = trace._cta(page, spec, i, block[stride * i : stride * (i + 1)])
        for c, r in zip(counters, result[:-1], strict=True):
            c.update(r)
        flags |= result[-1]
    core, issues, loops, active = counters
    need(
        core["outputs"] == spec.width * 512
        and sum(issues.values()) == core["issued"]
        and sum(loops.values()) == core["loop"]
        and sum(active.values()) == core["enabled"],
        "incomplete coverage",
    )
    return {
        "sample": sample,
        "summary": dict(core),
        "issues": dict(issues),
        "reduction": dict(loops),
        "enabled": dict(active),
    }, flags


def reconstruct(page, spec, step, proof, packed, strip):
    samples = spec["samples"]
    sizes = [v["width"] * 4096 for v in samples]
    same(sizes, spec["lengths"])
    same(proof["answers"], spec["answers"])
    need(
        0 < len(samples) <= 8
        and len(proof["answers"]) == len(samples)
        and all(digest(x) for x in proof["answers"])
        and proof["input"] == step["stdout"]
        and digest(step["stdout"])
        and not proof["measured"]
        and proof["bytes"] == spec["sizes"][page.kind],
        "changed output receipt",
    )
    blocks = [(16 if shape(s).width > 8 else 8) for s in samples]
    length = trace.size(page) * sum(blocks)
    bare = unpack(packed, length)
    same(
        strip,
        {
            "counters": sha(bare),
            "bytes": length,
            "stored": len(packed),
            "suppressed": sum(sizes),
        },
    )
    need(
        len(bare) == length and length + sum(sizes) == proof["bytes"],
        "changed redaction",
    )
    at = flags = 0
    rows = []
    for s, count in zip(samples, blocks, strict=True):
        end = at + count * trace.size(page)
        row, mask = replay_case(page, s, bare[at:end])
        rows.append(row)
        flags |= mask
        at = end
    same(rows, proof["rows"])
    same(hex(flags), proof["mask"])
    return rows, sum(blocks), sum(sizes) // 4


def programs(raw):
    a = get(raw, "asm482-pj8x0")
    b = get(raw, "asm489-read03")
    need(
        sha(raw["final491.json"]) == ir.CLAIM
        and sha(raw["plan493.md"]) == ir.PLAN
        and sha(encode(b)) == get(raw, "check489")["records"]["read03"],
        "wrong proof",
    )
    result = ir.pages(
        unpack(raw["sass482-pj8x0.z"]), a, unpack(raw["sass489-read03.z"]), b
    )
    bounds = get(raw, "before493")["images"]
    for k, page in result.items():
        need(
            page.program.code == unpack(raw["page493-" + k + ".z"])
            and sha(page.program.code) == bounds[k]["sha256"],
            "wrong page binary",
        )
        same(list(page.physical), bounds[k]["mapping"])
    return result


def replay(raw):
    plan = get(raw, "input493")
    receipts = get(raw, "checked493")
    coverage = get(raw, "evidence493")
    strips = get(raw, "counters494")
    monitors = get(raw, "monitors494")
    pages = programs(raw)
    need(
        sha(encode(plan)) == receipts["stamp"]
        and not any(
            (
                plan["device"],
                plan["approval"],
                receipts["actual_device"],
                coverage["approval"],
                coverage["gpu"],
                coverage["deploy"],
            )
        )
        and sha(encode(receipts)) == coverage["verified"],
        "unbound reference",
    )
    names = []
    corners = []
    actual = 0
    need(
        len(plan["order"]) == len(plan["records"]) == plan["labels"] == 17
        and set(plan["order"]) == set(plan["records"]),
        "missing cases",
    )
    for key in plan["order"]:
        item = plan["records"][key]
        first = item["samples"][0]
        mode = first["mode"]
        real = first["graph"] != -1
        need(
            all(
                s["mode"] == mode and (s["graph"] != -1) == real
                for s in item["samples"]
            )
            and key.startswith(("actual" if real else "corner") + mode),
            "different sample group",
        )
        if real:
            actual += len(item["samples"])
        else:
            corners.extend(item["samples"])
        order = ["single"] if mode == "legacy" else ["parent", mode]
        same(item["pages"], order)
        names.extend(["full493" + key + kind for kind in order])
    same(
        corners,
        [
            v.info()
            for mode in ("single", "pair", "legacy")
            for v in data.corners()
            if v.label() == mode
        ],
    )
    same({"real": actual, "synthetic": len(corners)}, plan["groups"])
    same(receipts["order"], names)
    need(
        len(names) == 31 and set(names) == set(receipts["workers"]) == set(strips),
        "missing worker",
    )
    rows = {k: [] for k in pages}
    totals = Counter()
    end = receipts["start"]
    for tag in names:
        worker = receipts["workers"][tag]
        key = worker["input"]
        kind = worker["page"]
        step = worker["step"]
        item = plan["records"][key]
        ticket = get(raw, "spent-" + tag)
        same(step, get(raw, "report-" + tag))
        need(
            tag == "full493" + key + kind == step["tag"]
            and end < ticket["t"]
            and ticket["page"] == sha(pages[kind].program.code)
            and ticket["input"] == item["vectors"]
            and ticket["binary"] == plan["binary"]
            and step["elapsed_ns"] > 0
            and step["status"] == 0
            and step["children"] == []
            and step["monitor"] == sha(monitors[tag + ".monitor"].encode("ascii"))
            and step["argv"] == sha(encode(["/bin198/host"]))
            and step["stderr"] == sha(b""),
            "worker changed",
        )
        end = ticket["t"] + step["elapsed_ns"]
        b = unpack(raw[tag + ".trace.z"])
        proof = json.loads(b)
        need(encode(proof) == b and sha(b) == worker["proof"], "proof mismatch")
        section, count, items = reconstruct(
            pages[kind], item, step, proof, raw[tag + ".steps.z"], strips[tag]
        )
        rows[kind].extend(section)
        totals["actual" if key.startswith("actual") else "synthetic"] += items
        totals["ctas"] += count
        totals["ns"] += step["elapsed_ns"]
        totals["raw"] += proof["bytes"]
    same(dict(totals), coverage["coverage"])
    need(end <= receipts["end"], "expired")
    return rows


def project(raw, rows):
    catalog = stat.transfer(rows)
    baseline = get(raw, "detail485")["results"]
    forecast = get(raw, "review490")["profiles"]["489"]["read03"]["rows"]
    maps = [
        tuple(h) for v in get(raw, "maps481") for block in v["blocks"] for h in block
    ]
    projected = []
    for hist, r, forecasted in zip(maps, baseline, forecast, strict=True):
        stats = stat.map_cost(hist, catalog)
        need(
            stats["map"] == r["histogram"]
            and stats["parent"]["global_input"] == r["base"]
            and stats["candidate"]["global_input"] == r["base"] - forecasted[3],
            "unmatched contrast",
        )
        projected.append(stats)
    need(len(projected) == 87, "missing map")
    metrics = {
        "primary": stat.group(projected[:9]),
        "independent": stat.group(projected[:66]),
        "other": stat.group(projected[66:]),
        "all": stat.group(projected),
    }
    return {
        "widths": stat.compare(catalog),
        "legacy": [catalog["legacy", i] for i in range(9)],
        "matrices": projected,
        "metrics": metrics,
        "hardware": False,
        "timing": False,
        "producer_included": False,
        "source_matches": 87,
        "adopt": False,
    }
