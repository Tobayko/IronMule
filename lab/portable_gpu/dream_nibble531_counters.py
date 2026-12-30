"""Recount the selected standalone stream without copying the model or answers.

The answer-free records establish operation counts. Bitwise equality at run
time is bound via the reference and worker digests. A fresh comparison would
also need the private operands and an independently computed reference.
"""

import json
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_nibble527_ir as ir
from . import dream_nibble529_trace as trace
from . import dream_nibble530_projection as roll
from . import dream_nibble531_screen as screen
from .dream_lanes512_counters import redacted
from .dream_match import need
from .dream_pairs494_counters import get, same, shape, unpack


def page531(raw):
    final = get(raw, "final526")
    before = get(raw, "begin526")
    record = final["receipts"][ir.KEY]
    unit = get(raw, "built-full526xsg6a")
    need(
        final["predecessor"] == get(raw, "final491")["receipts"]["reader"]["image"]
        and not final["device"]
        and not final["grant"]
        and final["performance"] is None
        and len(final["vetoes"]) == sum(final["vetoes"].values()) == 11
        and before["selected"] == [ir.KEY]
        and record["image"] == unit["cubin"]
        and sha(unpack(raw["declaration526-" + ir.KEY + ".z"])) == record["entry"],
        "unbound full image",
    )
    page = ir.standalone(
        screen.actions()[ir.KEY],
        unpack(raw["listing522" + ir.KEY + ".z"]),
        get(raw, "run522" + ir.KEY),
        record,
    )
    tag = get(raw, "before527")["images"]["parent"]
    need(
        page.program.code == unpack(raw["page527-parent.z"])
        and sha(page.program.code) == tag["sha256"] == trace.PROGRAM
        and len(page.physical) == tag["instructions"] == 1032
        and get(raw, "final504")["receipts"]["sgc"]["code"] == trace.CONTROL,
        "wrong image",
    )
    same(list(page.physical), tag["mapping"])
    return page


def mutations(raw):
    draft = get(raw, "before528")
    workers = get(raw, "checked528")
    times = 0
    last = workers["start"]
    orders = draft["order"]
    need(
        workers["manifest"] == sha(encode(draft))
        and not workers["device"]
        and last > get(raw, "built527")["end"] > get(raw, "before527")["t"]
        and len(orders) == 117
        and set(orders) == set(workers["receipts"]) == set(draft["interventions"])
        and draft["interventions"]["clean"]["image"] == trace.PROGRAM,
        "incorrect challenge",
    )
    failures = Counter()
    changed = []
    for name in orders:
        entry = draft["interventions"][name]
        receipt = workers["receipts"][name]
        tag = "inspect528" + name
        ticket = get(raw, "spent-" + tag)
        reply = get(raw, "result-" + tag)
        record = receipt["evidence"]
        same(reply, receipt["step"])
        need(
            ticket["image"] == entry["image"]
            and ticket["cpu"] == draft["worker"]
            and ticket["t"] > last
            and reply["tag"] == tag
            and record["confirmed"]
            and record["observed"] == entry["claim"]
            and (entry["claim"] == "identical") == (name == "clean"),
            "unconfirmed change",
        )
        last = ticket["t"] + reply["elapsed_ns"]
        times += reply["elapsed_ns"]
        failures[entry["claim"]] += 1
        if entry["claim"] == "different":
            need(
                0 < record["difference"] <= record["words"] == 8192,
                "missing numerical failure",
            )
            changed.append(record["difference"])
    need(last < workers["end"] and len(changed) == 90, "missing negative interval")
    summary = {
        "observed": dict(failures),
        "mutants": 116,
        "detected": 116,
        "minimum": min(changed),
        "maximum": max(changed),
        "purchased": times,
        "receipt": sha(encode(workers)),
        "words": 8192,
        "device": False,
        "grant": False,
        "service": False,
    }
    same(summary, get(raw, "veto528"))
    return summary


def reconstruct(
    page,
    samples,
    proof,
    measured,
    baseline,
    stride,
    dimensions=trace.STANDALONE,
    control_moves=48,
):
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
            *fields, flag = trace.block(
                page, info, i, view, original, dimensions, control_moves
            )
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


def packets(raw, page):
    plan = get(raw, "input529")
    control = get(raw, "input507")
    receipts = get(raw, "checked529")
    account = get(raw, "attested529")
    strips = get(raw, "counters531")
    older = get(raw, "counters512")
    need(
        account["verified"] == sha(encode(receipts))
        and receipts["stamp"] == sha(encode(plan))
        and plan["binary"] == get(raw, "built527")["binary"]
        and plan["parent"] == sha(encode(get(raw, "before527")))
        and plan["early"] == sha(encode(get(raw, "veto528")))
        and plan["data"] == control["data"] == "fused_preactivation"
        and plan["files"] == control["files"]
        and not any(
            (
                plan["device"],
                plan["model"],
                plan["approval"],
                receipts["actual_device"],
                receipts["service"],
                account["device"],
                account["grant"],
            )
        )
        and plan["order"]
        == [k for k in control["order"] if "parent" in control["records"][k]["pages"]]
        and plan["labels"] == len(set(plan["order"])) == len(plan["records"]) == 14
        and plan["groups"] == {"real": 68, "synthetic": 34},
        "different sample selection",
    )
    last = receipts["start"]
    stride = (
        trace.HEADER.size
        + trace.SITE.size * get(raw, "before505")["images"]["parent"]["instructions"]
    )
    need(stride == trace.HEADER.size + 1056 * trace.SITE.size, "incorrect parent size")
    names = []
    for key in plan["order"]:
        item = plan["records"][key]
        previous = control["records"][key]
        for k in ("answers", "bytes", "samples", "vectors", "lengths"):
            same(item[k], previous[k])
        lengths = [4096 * shape(s).width for s in item["samples"]]
        same(lengths, item["lengths"])
        need(
            item["pages"] == ["parent"] and len(lengths) == len(item["answers"]),
            "mixed specialization",
        )
        count = sum(8 if n <= 32768 else 16 for n in lengths)
        tag = "full529" + key + "parent"
        old = "full507" + key + "parent"
        names.append(tag)
        ticket = get(raw, "spent-" + tag)
        worker = receipts["workers"][tag]
        step = get(raw, "report-" + tag)
        same(step, worker["step"])
        need(
            ticket["t"] > last
            and ticket["binary"] == plan["binary"]
            and ticket["input"] == item["vectors"]
            and ticket["page"] == sha(page.program.code)
            and step["tag"] == tag
            and worker["input"] == key
            and worker["page"] == "parent"
            and step["stderr"] == sha(b"")
            and step["argv"] == sha(encode(["/bin198/host"])),
            "unbound execution",
        )
        last = ticket["t"] + step["elapsed_ns"]
        packed = unpack(raw[tag + ".trace.z"])
        proof = json.loads(packed)
        need(
            encode(proof) == packed
            and sha(packed) == worker["proof"]
            and not proof["measured"]
            and proof["input"] == step["stdout"],
            "trace mismatch",
        )
        same(proof["answers"], item["answers"])
        baseline = redacted(raw, old, older, stride * count)
        measured = redacted(raw, tag, strips, trace.size(page) * count)
        need(
            proof["bytes"] == item["sizes"]["parent"] == len(measured) + sum(lengths)
            and len(baseline) + sum(lengths) == previous["sizes"]["parent"]
            and strips[tag]["suppressed"] == sum(lengths) == older[old]["suppressed"],
            "missing result data",
        )
        yield (
            tag,
            item["samples"],
            proof,
            measured,
            baseline,
            stride,
            {
                "actual" if key.startswith("actual") else "synthetic": sum(lengths)
                // 4,
                "ctas": count,
                "ns": step["elapsed_ns"],
                "raw": proof["bytes"],
            },
        )
    same(names, receipts["order"])
    need(
        set(names) == set(receipts["workers"]) == set(strips)
        and last <= receipts["end"],
        "missing counters",
    )


def replay(raw):
    page = page531(raw)
    summary = mutations(raw)
    rows = []
    totals = Counter()
    patterns = {}
    for _, samples, proof, measured, baseline, stride, counts in packets(raw, page):
        rows.extend(reconstruct(page, samples, proof, measured, baseline, stride))
        totals.update(counts)
        for sample, sites in zip(samples, proof["sites"], strict=True):
            same(patterns.setdefault("parent" + str(shape(sample).width), sites), sites)
    account = get(raw, "attested529")
    same(account["patterns"], patterns)
    same(rows, account["rows"])
    same(account["totals"], dict(totals))
    need(
        totals["actual"] == 557056
        and totals["synthetic"] == 278528
        and totals["ctas"] == 1200
        and len(rows) == 102
        and len(patterns) == 17
        and sum(account["negative"].values()) == 308,
        "illegal coverage",
    )
    maps = [
        tuple(h) for v in get(raw, "maps481") for block in v["blocks"] for h in block
    ]
    view = roll.project(
        account,
        get(raw, "census507"),
        get(raw, "success511"),
        get(raw, "census511"),
        maps,
    )
    same(view, get(raw, "census530"))
    effects = get(raw, "effect530")
    need(
        effects["bind"] == sha(encode(view))
        and effects["proof"] == sha(encode(account))
        and sum(effects["veto"].values()) == 54,
        "incomplete comparison",
    )
    return dict(totals), summary, view
