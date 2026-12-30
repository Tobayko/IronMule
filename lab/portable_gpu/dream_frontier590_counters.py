"""Independently recount the combined seam intervention without any model material.

The archive contains counters and answer digests only. Live reproduction
of the numerical equality test still requires private operands.
"""

import json
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_frontier584_ir as ir
from . import dream_frontier585_views as views
from . import dream_frontier587_trace as trace
from . import dream_frontier588_projection as roll
from . import dream_nibble531_screen as screen
from .dream_lanes512_counters import redacted
from .dream_match import need
from .dream_nibble531_counters import reconstruct
from .dream_pairs494_counters import get, same, shape, unpack


def pages590(raw):
    final = get(raw, "final583")
    before = get(raw, "begin583")
    record = final["receipts"][ir.KEY]
    unit = get(raw, "built-full583xpg3a")
    need(
        final["predecessor"] == get(raw, "final491")["receipts"]["reader"]["image"]
        and not final["device"]
        and not final["grant"]
        and final["performance"] is None
        and len(final["vetoes"]) == sum(final["vetoes"].values()) == 11
        and before["selected"] == [ir.KEY]
        and record["image"] == unit["cubin"]
        and sha(unpack(raw["declaration583-" + ir.KEY + ".z"])) == record["entry"]
        and get(raw, "final504")["receipts"]["ec"]["code"] == trace.CONTROL,
        "unbound full image",
    )
    suffix = "581" + ir.full.WINNER
    params = (
        screen.actions()[ir.KEY],
        unpack(raw["listing" + suffix + ".z"]),
        get(raw, "run" + suffix),
        record,
        unpack(raw["declaration" + suffix + ".z"]),
    )
    pages = ir.pages(*params)
    src, proof = views.sources(ir.instructions(*params), pages)
    same(proof, get(raw, "decision585"))
    before_host = get(raw, "before585")
    same({k: sha(v) for k, v in src.items()}, before_host["source"])
    for path, page in pages.items():
        same(before_host["images"][path], page.document())
        need(
            page.program.code == unpack(raw["page585-" + path + ".z"]),
            "changed physical image",
        )
    return pages


def mutations(raw, pages):
    draft = get(raw, "before586")
    workers = get(raw, "checked586")
    times = 0
    last = workers["start"]
    orders = draft["order"]
    need(
        workers["manifest"] == sha(encode(draft))
        and not workers["device"]
        and last > get(raw, "built585")["end"] > get(raw, "before585")["t"]
        and draft["worker"] == get(raw, "built585")["binary"]
        and len(orders) == 264
        and set(orders) == set(workers["receipts"]) == set(draft["interventions"]),
        "incorrect challenge",
    )
    expected = {}
    for k, page in pages.items():
        expected["clean" + k] = {
            "image": sha(page.program.code),
            "claim": "identical",
            "kind": k,
            "pc": None,
        }
        for name, obj, claim, pc in views.cases(page):
            expected[k + name] = {
                "image": sha(obj),
                "claim": claim,
                "pc": pc,
                "kind": k,
            }
    same(expected, draft["interventions"])
    failures = Counter()
    changed = []
    for name in orders:
        entry = expected[name]
        receipt = workers["receipts"][name]
        tag = "inspect586" + name
        ticket = get(raw, "spent-" + tag)
        reply = get(raw, "result-" + tag)
        record = receipt["evidence"]
        same(reply, receipt["step"])
        need(
            ticket["image"] == entry["image"]
            and ticket["cpu"] == draft["worker"]
            and ticket["sha256"] == draft["inputs"][entry["kind"]]["batch"]
            and ticket["t"] > last
            and reply["tag"] == tag
            and record["confirmed"]
            and record["observed"] == entry["claim"]
            and reply["stderr"] == sha(b"")
            and reply["argv"] == sha(encode(["/bin198/host", "probe"])),
            "unconfirmed change",
        )
        last = ticket["t"] + reply["elapsed_ns"]
        times += reply["elapsed_ns"]
        failures[entry["claim"]] += 1
        if entry["claim"] in ("different", "identical"):
            same(
                record["words"], [8192, 8192] if entry["kind"] == "single" else [16384]
            )
            need(
                all(
                    type(v) is int
                    and 0 <= v <= n
                    and bool(v) == (entry["claim"] == "different")
                    for v, n in zip(record["difference"], record["words"], strict=True)
                ),
                "bad numeric outcome",
            )
            if entry["claim"] == "different":
                changed.extend(record["difference"])
    need(last < workers["end"] and len(changed) == 270, "missing negative interval")
    summary = {
        "observed": dict(failures),
        "mutants": 262,
        "detected": 262,
        "minimum": min(changed),
        "maximum": max(changed),
        "purchased": times,
        "receipt": sha(encode(workers)),
        "words": 32768,
        "device": False,
        "grant": False,
        "service": False,
    }
    same(summary, get(raw, "veto586"))
    return summary


def packets(raw, pages):
    plan = get(raw, "input587")
    control = get(raw, "input507")
    receipts = get(raw, "checked587")
    account = get(raw, "attested587")
    strips = get(raw, "counters590")
    older = get(raw, "counters512")
    need(
        account["verified"] == sha(encode(receipts))
        and receipts["stamp"] == sha(encode(plan))
        and plan["binary"] == get(raw, "built585")["binary"]
        and plan["parent"] == sha(encode(get(raw, "before585")))
        and plan["early"] == sha(encode(get(raw, "veto586")))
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
        and plan["order"] == control["order"]
        and plan["labels"] == len(set(plan["order"])) == len(plan["records"]) == 17
        and plan["groups"] == {"real": 68, "synthetic": 52},
        "different sample selection",
    )
    last = receipts["start"]
    names = []
    for key in plan["order"]:
        item = plan["records"][key]
        need(len(item["pages"]) == 1, "missing view")
        kind = item["pages"][0]
        need(kind in pages, "unexpected view")
        page = pages[kind]
        stride = trace.HEADER.size + trace.SITE.size * trace.PREVIOUS[kind]
        need(
            get(raw, "before505")["images"][kind]["instructions"]
            == trace.PREVIOUS[kind],
            "wrong control stride",
        )
        previous = control["records"][key]
        for k in ("answers", "bytes", "samples", "vectors", "lengths"):
            same(item[k], previous[k])
        lengths = [4096 * shape(s).width for s in item["samples"]]
        same(lengths, item["lengths"])
        need(
            item["pages"] == [k for k in previous["pages"] if k != "parent"]
            and len(lengths) == len(item["answers"]),
            "mixed specialization",
        )
        count = sum(8 if n <= 32768 else 16 for n in lengths)
        tag = "full587" + key + kind
        old = "full507" + key + kind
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
            and worker["page"] == kind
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
            proof["bytes"] == item["sizes"][kind] == len(measured) + sum(lengths)
            and len(baseline) + sum(lengths) == previous["sizes"][kind]
            and strips[tag]["suppressed"] == sum(lengths) == older[old]["suppressed"],
            "missing result data",
        )
        recent = get(raw, "checked550")
        prior = "full550" + key + kind
        expected = get(raw, "input550")["records"][key]
        for k in ("answers", "bytes", "samples", "vectors", "lengths"):
            same(item[k], expected[k])
        size = (trace.HEADER.size + trace.SITE.size * trace.RECENT[kind]) * count
        need(
            get(raw, "before548")["images"][kind]["instructions"] == trace.RECENT[kind]
            and len(redacted(raw, prior, get(raw, "counters552"), size)) == size
            and size + sum(lengths) == expected["sizes"][kind]
            and recent["stamp"] == sha(encode(get(raw, "input550")))
            and not recent["actual_device"],
            "missing previous full reader",
        )
        same(
            worker["recent"],
            {
                "current": step["stdout"],
                "control": recent["workers"][prior]["step"]["stdout"],
                "words": sum(lengths) // 4,
                "answers": item["answers"],
            },
        )
        immediate = get(raw, "checked567")
        prior = "full567" + key + kind
        expected = get(raw, "input567")["records"][key]
        for k in ("answers", "bytes", "samples", "vectors", "lengths"):
            same(item[k], expected[k])
        size = (trace.HEADER.size + trace.SITE.size * trace.IMMEDIATE[kind]) * count
        need(
            get(raw, "before565")["images"][kind]["instructions"]
            == trace.IMMEDIATE[kind]
            and len(redacted(raw, prior, get(raw, "counters570"), size)) == size
            and size + sum(lengths) == expected["sizes"][kind]
            and immediate["stamp"] == sha(encode(get(raw, "input567")))
            and not immediate["actual_device"],
            "missing immediate reader",
        )
        same(
            worker["immediate"],
            {
                "current": step["stdout"],
                "control": immediate["workers"][prior]["step"]["stdout"],
                "words": sum(lengths) // 4,
                "answers": item["answers"],
            },
        )
        yield (
            tag,
            kind,
            item["samples"],
            proof,
            measured,
            baseline,
            stride,
            {
                "actual" if key.startswith("actual") else "synthetic": sum(lengths)
                // 4,
                "ctas": count,
                "recent": sum(lengths) // 4,
                "immediate": sum(lengths) // 4,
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
    pages = pages590(raw)
    summary = mutations(raw, pages)
    rows = {k: [] for k in pages}
    totals = Counter()
    patterns = {}
    for _, kind, samples, proof, measured, baseline, stride, counts in packets(
        raw, pages
    ):
        page = pages[kind]
        rows[kind].extend(
            reconstruct(
                page,
                samples,
                proof,
                measured,
                baseline,
                stride,
                trace.DIMENSIONS,
                trace.TRANSFERS[kind],
            )
        )
        totals.update(counts)
        for sample, sites in zip(samples, proof["sites"], strict=True):
            same(
                patterns.setdefault(sample["mode"] + str(shape(sample).width), sites),
                sites,
            )
    account = get(raw, "attested587")
    same(account["patterns"], patterns)
    same(rows, account["rows"])
    same(account["totals"], dict(totals))
    need(
        totals["actual"] == 557056
        and totals["synthetic"] == 352256
        and totals["ctas"] == 1344
        and len(rows["single"]) == 72
        and len(rows["pair"]) == 48
        and len(patterns) == 26
        and sum(account["negative"].values()) == 476,
        "illegal coverage",
    )
    view = roll.perform(
        account,
        get(raw, "attested529"),
        get(raw, "measured573"),
        get(raw, "maps571"),
        get(raw, "maps481"),
        raw["plan588.md"],
        get(raw, "census568"),
        get(raw, "census551"),
    )
    same(view, get(raw, "census588"))
    review = get(raw, "independent588")
    need(
        review["proof"] == sha(encode(view))
        and review["histograms"] == 237
        and sum(review["failures"].values()) == 403
        and not any(review[k] for k in ("device", "service", "grant")),
        "incomplete comparison",
    )
    return dict(totals), summary, view
