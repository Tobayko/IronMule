"""Reproduce the grouped reader comparison from answer-free CTA streams."""

import json
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_lanes505_ir as ir
from . import dream_lanes505_trace as trace
from . import dream_lanes507_cross as cross
from .dream_match import need
from .dream_pairs494_counters import digest, get, same, shape, unpack


def pages(raw):
    streams = {
        k: (unpack(raw["listing" + h + ".z"]), get(raw, "run" + h))
        for k, h in (("sgc", "497sgc"), ("ec", "503"))
    }
    current = ir.screens(streams)
    bounds = get(raw, "before505")["images"]
    for k, page in current.items():
        need(
            page.program.code == unpack(raw["page505-" + k + ".z"])
            and sha(page.program.code) == bounds[k]["sha256"],
            "wrong machine",
        )
        same(list(page.physical), bounds[k]["mapping"])
    return current


def redacted(raw, tag, strips, n):
    packed = raw[tag + ".steps.z"]
    blob = unpack(packed, n)
    require = strips[tag]
    need(
        len(blob) == n
        and require["bytes"] == n
        and require["stored"] == len(packed)
        and sha(blob) == require["counters"],
        "different counts",
    )
    return blob


def reconstruct(page, samples, proof, measured, baseline, stride):
    step = trace.size(page)
    at = prev = 0
    mask = 0
    rows = []
    for sample, trial, checks in zip(
        samples, proof["rows"], proof["sites"], strict=True
    ):
        info = shape(sample)
        blocks = 16 if info.width > 8 else 8
        need(len(checks) == blocks, "missing CTAs")
        parts = {k: Counter() for k in ("summary", "issues", "reduction", "enabled")}
        for i in range(blocks):
            view = measured[at : at + step]
            original = baseline[prev : prev + trace.HEADER.size]
            *fields, flag = trace._cta(page, info, i, view, original)
            for total, values in zip(parts.values(), fields, strict=True):
                total.update(values)
            need(sha(view[trace.HEADER.size :]) == checks[i], "changed opcode record")
            mask |= flag
            at += step
            prev += stride
        counters = parts["summary"]
        need(
            counters["outputs"] == info.width * 512
            and all(
                parts[k].total() == counters[t]
                for k, t in (
                    ("issues", "issued"),
                    ("enabled", "enabled"),
                    ("reduction", "loop"),
                )
            ),
            "missing instruction",
        )
        row = {"sample": sample, **{k: dict(v) for k, v in parts.items()}}
        same(row, trial)
        rows.append(row)
    need(
        at == len(measured) and prev == len(baseline) and proof["mask"] == hex(mask),
        "incomplete CTA evidence",
    )
    return rows


def replay(raw):
    machine = pages(raw)
    control = get(raw, "input493")
    plan = get(raw, "input507")
    receipts = get(raw, "checked507")
    prior = get(raw, "before493")["images"]
    strips = get(raw, "counters512")
    older = get(raw, "counters494")
    review = get(raw, "evidence507")
    totals = Counter()
    need(
        sha(encode(receipts)) == review["verified"]
        and sha(encode(plan)) == receipts["stamp"]
        and not any(
            (
                plan["model"],
                plan["device"],
                plan["approval"],
                receipts["actual_device"],
                receipts["service"],
                review["approval"],
                review["gpu"],
                review["deploy"],
            )
        )
        and plan["parent"] == sha(encode(get(raw, "before505")))
        and plan["binary"] == get(raw, "built505")["binary"]
        and plan["early"] == sha(encode(get(raw, "veto506")))
        and plan["data"] == "fused_preactivation",
        "unknown scope",
    )
    for k in ("files", "groups", "labels", "order"):
        same(plan[k], control[k])
    need(len(plan["order"]) == len(plan["records"]) == 17, "incomplete cases")
    names = []
    last = receipts["start"]
    rows = {kind: [] for kind in machine}
    for key in plan["order"]:
        item = plan["records"][key]
        same({**item, "sizes": None}, {**control["records"][key], "sizes": None})
        samples = item["samples"]
        need(
            len(samples) == len(item["answers"])
            and all(digest(x) for x in item["answers"]),
            "missing measurement",
        )
        lengths = [shape(s).width * 4096 for s in samples]
        same(item["lengths"], lengths)
        blocks = sum(8 if n <= 32768 else 16 for n in lengths)
        for kind in item["pages"]:
            tag = "full507" + key + kind
            old = "full493" + key + kind
            names.append(tag)
            page = machine[kind]
            worker = receipts["workers"][tag]
            step = get(raw, "report-" + tag)
            ticket = get(raw, "spent-" + tag)
            same(step, worker["step"])
            need(
                key == worker["input"]
                and worker["page"] == kind
                and step["tag"] == tag
                and last < ticket["t"]
                and ticket["page"] == sha(page.program.code)
                and ticket["input"] == item["vectors"]
                and ticket["binary"] == plan["binary"],
                "worker mismatch",
            )
            last = ticket["t"] + step["elapsed_ns"]
            packed = unpack(raw[tag + ".trace.z"])
            proof = json.loads(packed)
            need(
                encode(proof) == packed
                and sha(packed) == worker["proof"]
                and not proof["measured"]
                and proof["input"] == step["stdout"],
                "incomplete trace",
            )
            same(proof["answers"], item["answers"])
            stride = trace.HEADER.size + trace.SITE.size * prior[kind]["instructions"]
            baseline = redacted(raw, old, older, stride * blocks)
            measured = redacted(raw, tag, strips, trace.size(page) * blocks)
            need(
                proof["bytes"] == item["sizes"][kind] == len(measured) + sum(lengths)
                and len(baseline) + sum(lengths)
                == control["records"][key]["sizes"][kind]
                and strips[tag]["suppressed"]
                == sum(lengths)
                == older[old]["suppressed"],
                "unexpected redaction",
            )
            rows[kind].extend(
                reconstruct(page, samples, proof, measured, baseline, stride)
            )
            totals["actual" if key.startswith("actual") else "synthetic"] += (
                sum(lengths) // 4
            )
            totals["ctas"] += blocks
            totals["ns"] += step["elapsed_ns"]
            totals["raw"] += proof["bytes"]
    same(dict(totals), review["coverage"])
    same(names, receipts["order"])
    need(
        len(names) == 31
        and set(names) == set(receipts["workers"]) == set(strips)
        and last <= receipts["end"],
        "missing reader",
    )
    maps = [
        tuple(h) for v in get(raw, "maps481") for block in v["blocks"] for h in block
    ]
    archive = get(raw, "census493")
    need(
        sha(encode(archive)) == get(raw, "evidence493")["profile"], "different baseline"
    )
    census = cross.project(cross.profile.transfer(rows), archive, maps)
    same(census, get(raw, "census507"))
    need(sha(encode(census)) == review["profile"], "incomplete accounting")
    return review["coverage"]
