"""Bind complete reader profiles to one independently verified tagged producer."""

import struct

from ironmule import expert_shape_profile as charge
from ironmule import expert_table
from ironmule._experience_store import encode, sha

from . import dream_lanes511_activity as active
from . import dream_occupancy651_corpus as corpus
from .dream_match import need
from .dream_pairs494_counters import get, same

MACHINE = active.base
LAYOUT = MACHINE.LAYOUT
CHARGES = charge.BASE + charge.EXTRA
LABELS = ("v583", "v632", "v646")
TABLES = {
    "census588.json": "64606ea8cab26aabcaa0fd19f3e98ffa5cfc39dd831f8b3e2f1bb7b793423006",
    "counters636.json": "6ec89d8968bf1ace1fd0f46036e3c972b626ac070d476e5d5ff6a04e635a2be1",
    "counters650.json": "fa266bde1a8e2625d74581cdab3c13518188345b922238b57b5ce83622157242",
}
STUDY = "b48b5e8b4498de2ee452b10653cc96455b6fe74ccab0dfcf21b25c4e40917d62"


def inventory(raw):
    for k, v in TABLES.items():
        need(sha(raw[k]) == v, "unbound charge")
    old = get(raw, "census588")["widths"]
    initial, final = (
        get(raw, key)["outcomes"] for key in ("counters636", "counters650")
    )
    need(
        len(old) == 17 and set(initial) == set(final) and len(final) == 26,
        "wrong profiles",
    )
    prices = []
    for i, pre in enumerate(old):
        label = ("single" if i <= 8 else "pair") + str(i)
        a, b = initial[label], final[label]
        same(i, pre["width"])
        row = pre["trial"]["summary"]
        for before, report in ((row, a), (a["current"], b)):
            same(report["before"], {k: before[k] for k in charge.BASE})
            same(
                report["change"],
                {k: report["current"][k] - before[k] for k in charge.BASE},
            )
        if i not in (3, 4):
            same(a["current"], b["current"])
        prices.append((row, a["current"], b["current"]))
    return {
        k: (charge.table(t), t)
        for k, t in zip(LABELS, zip(*prices, strict=True), strict=True)
    }


def profile(tables, hits, producer):
    """Count from actual per-expert extents, guarding against slot and lane drift."""
    charge_by = {}
    columns = [0] * 17
    for _, lo, hi, tag in expert_table.reference(hits):
        if tag > 8:
            continue
        n = hi - lo + max(tag, 0)
        need((tag < 0) == (n == 0) and (tag > 0) == (n > 8), "wrong tail")
        columns[n] += 1
    for key in LABELS:
        identity, reader = tables[key]
        item = charge.account(hits, producer, reader, identity)
        same(item["widths"], columns)
        expected = {
            k: sum(v * price[k] for v, price in zip(columns, reader, strict=True))
            for k in CHARGES
        }
        same(item["reader"], expected)
        charge_by[key] = item
    widths = columns
    compact = sum(widths[1:3])
    moved = sum(widths[3:5])
    ordinary = sum(widths[3:9])
    metrics = {k: report["combined"] for k, report in charge_by.items()}
    cost = {k: v["issued"] for k, v in metrics.items()}
    need(
        cost["v632"] - cost["v646"] == 41280 * moved
        and cost["v583"] - cost["v632"]
        == 41216 * widths[1] + 42112 * widths[2] + 832 * ordinary,
        "incorrect boundary charge",
    )
    for key in ("global_input", "global_output"):
        need(len({v[key] for v in metrics.values()}) == 1, "changed request extent")
    for field, amount in [
        ("shared_write", 73728),
        ("shared_read", 524288),
        ("mma", 0),
        ("fp32_fma", 524288),
    ]:
        a, b, c = (charge_by[k]["reader"][field] for k in LABELS)
        need(
            a - b == amount * compact and b - c == amount * moved,
            "unexpected arithmetic or traffic",
        )
    return charge_by


def same_archive(tables, source, changes, cases):
    """Use every older graph and the independently calculated differential."""
    for k in ("original", "expanded"):
        rows = source[k]["records"]
        need(type(rows) is list and len(rows) == len(cases[k]), "incomplete panel")
    checked = []
    for role in ("original", "expanded"):
        for x, y in zip(cases[role], source[role]["records"], strict=True):
            z = changes[len(checked)]
            need(
                z["index"] == len(checked) and sha(encode(x)) == y["identity"]["map"],
                "missing layer",
            )
            profiles = profile(tables, tuple(x), y["writer"])
            for lab, amount in zip(
                LABELS, [y["before"], y["after"], z["after"]], strict=True
            ):
                same(profiles[lab]["combined"], amount)
                same(profiles[lab]["widths"], y["widths"])
            checked.append(sha(encode(profiles)))
    need(len(checked) == len(changes) == 246, "bad archive")
    return checked


def _answer(key, ids):
    n, h, dst, reverse = MACHINE.permutation(ids)
    table = expert_table.reference(h)
    slots = b"".join(
        expert_table.ROW.pack(
            e,
            lo,
            hi,
            0 if key == "plain" else expert_table.word(LAYOUT, e, max(tag, 0)),
        )
        for e, lo, hi, tag in table
    )
    vectors = struct.pack(f"<{16 * n}I", *reverse, *dst)
    part = active.exact(key, ids) + vectors + slots
    need(len(part) == MACHINE.size(key, n), "wrong byte extent")
    return part


def compare(record, ids, responses, tables):
    need(set(responses) == {"plain", "tagged"}, "missing writer")
    exact = {key: active.audit(key, ids, v) for key, v in responses.items()}
    plain, tagged = (exact[k] for k in ("plain", "tagged"))
    for key in ("map", "ids", "n"):
        same(record[key], plain[key])
        same(record[key], tagged[key])
    for key in ("permutation", "empty", "before_leader"):
        same(plain[key], tagged[key])
    need(plain["grouped"] == 0 and plain["table"] != tagged["table"], "no tag")
    n, h, _, _ = MACHINE.permutation(ids)
    layout = charge.Layout.count(h)
    producer = tagged["metrics"]
    need(
        producer["issued"] - plain["metrics"]["issued"] == layout.writer
        and layout.columns == n,
        "writer not conserved",
    )
    for key in charge.BASE[3:]:
        need(producer[key] == plain["metrics"][key], "writer transfer")
    observed = {"identity": record, "groups": layout.paired, "singles": layout.single}
    layer = corpus.assignment.join(
        record["index"], ids, responses["tagged"], tagged, observed
    )
    selected, info = corpus.groups(layer, corpus.PRIMARY)
    item = layer.record()
    same(item["widths"], list(layout.widths))
    costs = profile(tables, h, producer)
    current = costs["v646"]
    need(
        info["submitted_words"] == 1024 * len(ids)
        and info["submitted_ctas"] == item["ctas"]
        and info["changed"] == current["bands"]["3-4"]["groups"]
        and info["changed_words"] == 1024 * current["bands"]["3-4"]["assignments"],
        "wrong ablation size",
    )
    order = [
        [mode, len(rows), sha(b"".join(c.header() for c in rows))]
        for mode, rows in selected
    ]
    activity = {k: costs[k]["reader"] for k in LABELS}
    totals = {k: costs[k]["combined"] for k in LABELS}
    return {
        "identity": record,
        "counts": sha(encode(costs)),
        "writer": exact,
        "layer": item,
        "expected": info,
        "order": sha(encode(order)),
        "reader": activity,
        "totals": totals,
        "bands": current["bands"],
    }, layer


def forecast(record, ids, tables):
    return compare(
        record, ids, {k: _answer(k, ids) for k in ("plain", "tagged")}, tables
    )[0]
