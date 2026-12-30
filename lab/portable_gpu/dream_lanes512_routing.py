"""Replay the preserved producer counters without exporting private ID lists.

The archived permutation is a digest. The public evidence cannot reproduce
private token order, or validate a new worker's answers without private IDs.
"""

from collections import Counter

from ironmule import expert_table
from ironmule._experience_store import encode, sha

from . import dream_lanes510_verify as producer
from . import dream_lanes511_total as both
from .dream_match import need
from .dream_pairs494_counters import digest, get, same, unpack


def table(counts, tagged):
    rows = expert_table.reference(counts)
    layout = producer.LAYOUT if tagged else None
    data = b"".join(
        expert_table.ROW.pack(
            e, low, hi, expert_table.word(layout, e, max(code, 0)) if layout else 0
        )
        for e, low, hi, code in rows
    )
    codes = expert_table.verify(counts, data, layout=layout, expected_sha256=sha(data))
    return {
        "record": sha(encode(list(codes))),
        "table": sha(data),
        "empty": sum(v < 0 for v in codes),
        "grouped": sum(0 < v <= 8 for v in codes),
    }


def count_view(key, n, raw, doc):
    at = 256 * producer.BLOCK.size
    rows = list(producer.BLOCK.iter_unpack(raw[:at]))
    totals = [sum(col) for col in zip(*rows, strict=True)]
    counts = tuple(r[7] for r in rows)
    same(doc["counts"], totals)
    need(
        doc["hardware"] is False
        and doc["n"] == n
        and len(rows) == 256
        and sum(counts) == 8 * n
        and max(counts) <= n
        and sha(encode(list(counts))) == doc["map"],
        "changed histogram",
    )
    tagged = key == "tagged"
    expected, issued = producer.issue_model(counts, tagged)
    for r, c, (front, tail, words) in zip(rows, counts, expected, strict=True):
        (
            a,
            b,
            u,
            v,
            la,
            lb,
            rd,
            ix,
            out,
            tab,
            loads,
            writes,
            vote,
            red,
            carry,
            stored,
        ) = r
        need(
            (a, b) == (front, tail)
            and u <= a
            and v <= b
            and u <= la <= u * 32
            and lb == v
            and rd == 8 * n
            and carry == rd - 4
            and tab == words
            and ix == out == loads == writes == c
            and vote == 4 * ((n + 15) // 16)
            and red == 1
            and 0 <= words + 2 * c - stored <= 12,
            "block mismatch",
        )
    need(totals[-1] == 20 * n + 1012, "lost output carries")
    same(
        {k: doc[k] for k in ("record", "table", "grouped", "empty")},
        table(counts, tagged),
    )
    pcs = producer.scopes(key)
    by_site = Counter()
    for pc, (a, b, c) in zip(pcs, producer.SITE.iter_unpack(raw[at:]), strict=True):
        need(
            a == issued[pc] and b <= a and b <= c <= 32 * b and (pc <= 2118 or b == c),
            "invalid activity",
        )
        by_site.update({"issued": a, "enabled": b, "lanes": c})
    need(
        sha(raw[at:]) == doc["sites"]
        and all(digest(doc[k]) for k in ("ids", "permutation", "payload")),
        "missing private binding",
    )
    whole = {
        k: totals[j * 2] + totals[j * 2 + 1] for j, k in enumerate(both.FIELDS[:3])
    }
    same(dict(by_site), whole)
    for i, phase in enumerate(("before_leader", "leader")):
        same(doc[phase], {k: totals[j * 2 + i] for j, k in enumerate(both.FIELDS[:3])})
    same(
        doc["metrics"],
        whole
        | {
            "global_input": 4 * totals[6],
            "global_output": 4 * sum(totals[7:10]),
            "shared_read": 4 * totals[10],
            "shared_write": 4 * totals[11],
        },
    )
    return counts


def section(raw, edition, prefix, inputs, maps, strips, markers, earliest):
    book = get(raw, "book" + edition)
    summary = get(raw, "success" + edition)
    review = get(raw, "audit" + edition)
    guard = review["result"]
    observations = summary["responses"]
    need(
        not summary["device"]
        and not book["device"]
        and summary["performance"] is None
        and summary["seed"] == sha(encode(book))
        and guard["response"] == sha(encode(summary))
        and guard["outputs"] == sha(encode(observations))
        and guard["blocks"] == len(inputs) * 512
        and set(observations) == {"plain", "tagged"}
        and all(len(s) == len(inputs) for s in observations.values()),
        "invalid experiment",
    )
    order = []
    elapsed = 0
    last = summary["start"]
    need(last > earliest, "overlapping experiment")
    for start in range(0, len(inputs), 9):
        name = f"g{start // 9:02}"
        item = book["packs"][name]
        sides = ["plain", "tagged"][:: 1 if start % 2 == 0 else -1]
        same(item["order"], sides)
        stop = min(len(inputs), start + 9)
        need(item["start"] == start and len(item["n"]) == stop - start, "wrong group")
        for key in sides:
            tag = prefix + name + key
            order.append(tag)
            step = get(raw, "result-" + tag)
            ticket = get(raw, "spent-" + tag)
            same(
                ticket,
                {
                    "t": ticket["t"],
                    "ir": book["programs"][key],
                    "input": item["input"],
                    "worker": book["worker"],
                },
            )
            need(
                ticket["t"] > last and step["tag"] == tag and tag not in markers,
                "missing execution",
            )
            markers.add(tag)
            last = ticket["t"] + step["elapsed_ns"]
            elapsed += step["elapsed_ns"]
            batch = observations[key][start:stop]
            same(
                summary["steps"][tag],
                {"step": step, "name": name, "key": key, "rows": sha(encode(batch))},
            )
            blob = raw[tag + ".routes.z"]
            stride = (
                256 * producer.BLOCK.size
                + len(producer.scopes(key)) * producer.SITE.size
            )
            data = unpack(blob, stride * len(batch))
            same(
                strips[tag],
                {
                    "bytes": len(data),
                    "stored": len(blob),
                    "counters": sha(data),
                    "suppressed": sum(80 * n + 4096 for n in item["n"]),
                },
            )
            need(len(data) == stride * len(batch), "truncated prefix")
            for j, (doc, n) in enumerate(zip(batch, item["n"], strict=True)):
                observed = count_view(key, n, data[j * stride : (j + 1) * stride], doc)
                need(doc["ids"] == inputs[start + j], "different source")
                if maps is not None:
                    need(observed == maps[start + j], "different order")
    same(order, guard["order"])
    same(order, summary["order"])
    need(
        last <= summary["finish"]
        and set(order) == set(summary["steps"])
        and guard["worker_time_ns"] == elapsed,
        "incorrect ledger",
    )
    return observations, summary["finish"]


def replay(raw):
    strips = get(raw, "routing512")
    markers = set()
    veto = get(raw, "challenge510")
    gate = get(raw, "before510")
    need(
        veto["input"] == sha(encode(gate))
        and set(gate["changes"]) == set(veto["receipts"])
        and len(veto["receipts"]) == 8
        and not veto["grant"],
        "invalid fault controls",
    )
    for k, item in veto["receipts"].items():
        same(item["step"], get(raw, "result-bad510" + k))
        need(item["detected"] == gate["changes"][k]["expect"], "wrong rejection")
    need(
        len(gate["inputs"]) == 162 and len(set(gate["inputs"])) == 162,
        "missing synthetic",
    )
    _, last = section(
        raw, "510", "domain510", gate["inputs"], None, strips, markers, veto["end"]
    )
    inputs = [v["ids"] for row in get(raw, "draft484")["rows"] for v in row["source"]]
    maps = [
        tuple(h) for v in get(raw, "maps481") for block in v["blocks"] for h in block
    ]
    need(len(inputs) == len(maps) == 87, "incomplete capture")
    responses, _ = section(raw, "511", "actual511", inputs, maps, strips, markers, last)
    need(set(strips) == markers and len(markers) == 56, "unmatched worker")
    rows, summary = both.replay(get(raw, "census507"), responses)
    same(summary, get(raw, "census511"))
    need(sha(encode(summary)) == get(raw, "audit511")["summary"], "different result")
    return rows, summary
