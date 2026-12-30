"""Reprice the two captured traffic panels without merging physical launches."""

from ironmule._experience_store import encode, sha
from ironmule.expert_issue_bound import Envelope
from ironmule.expert_seam_cost import Layout

from . import dream_frontier573_groups as traffic
from .dream_match import need
from .dream_pairs494_counters import same

old = traffic.transfer
profile = old.history.profile
FIELDS = old.FIELDS
ARMS = (*traffic.LABELS, "v583")
PINS = (
    "482a74c8b58855069b752dc4a13b197f2b6cffc465ed916fe45cff3e8478b2c4",
    "6044810bbd2ae770dfb69c5708a39d73067b7bbe9b927be61dd0e0ff09bd6570",
    "30de64bea9b9b2dd6968f32884f4f325a6d99b63c147d423b016743108183aef",
    "91ce496b89a2ab54eaee3bed7fbe5ad9c04bc08dff8f757c8bb91a01012cc93e",
    "d6a893c7f53117df5a427c06994a85d9a41180941516403f8261aaa7801156d8",
    "0b25c0ec217b21823aa9fa276337dbf5250f513a5fad336dbca6783588d225d0",
)


def catalogue(samples, reference, before):
    need(
        set(samples) == {"pair", "single"}
        and len(samples["pair"]) == 48
        and len(samples["single"]) == 72
        and len(reference) == 102,
        "missing view",
    )
    for kind, group in samples.items():
        same(
            [row["sample"] for row in group if row["sample"]["mode"] != "legacy"],
            [row["sample"] for row in reference if row["sample"]["mode"] == kind],
        )
    cat = profile.transfer(samples | {"parent": reference})
    widths = profile.compare(cat)
    outcome = []
    for i, (current, parent) in enumerate(zip(widths, before, strict=True)):
        need(
            i == current["width"] == parent["width"]
            and current["parent"] == parent["parent"],
            "width drift",
        )
        a = parent["trial"]
        b = current["trial"]
        need(
            all(a["summary"][f] == b["summary"][f] for f in old.history.cross.TRAFFIC),
            "changed work",
        )
        changes = {
            field: profile.delta(a[field], b[field])
            for field in ("summary", "issues", "enabled", "reduction")
        }
        for field, label in (
            ("issues", "issued"),
            ("enabled", "enabled"),
            ("reduction", "loop"),
        ):
            need(
                sum(changes[field].values()) == changes["summary"].get(label, 0),
                "inconsistent count",
            )
        need(
            changes["summary"].get("loop", 0) == (-7 * 512 if i > 8 else 0),
            "incorrect depth",
        )
        outcome.append(changes)
    envelope = Envelope(
        tuple(r["difference"]["summary"].get("issued", 0) for r in widths)
    )
    return cat, widths, outcome, envelope


def initial(current):
    return [
        {
            "identity": {"index": i, "map": v["map"], "ids": v["ids"], "n": v["n"]},
            "groups": v["groups"],
            "totals": {
                key: v["total"][label]
                for key, label in zip(
                    traffic.LABELS, ("x_sg6", "v552", "x_pg9"), strict=True
                )
            },
        }
        for i, v in enumerate(current["records"])
    ]


def reprice(i, measure, hits, current, prior, candidate, limit):
    ident = measure["identity"]
    layout = Layout.count(hits)
    n = layout.columns
    prev, older, new = [
        profile.map_cost(hits, table) for table in (current, prior, candidate)
    ]
    need(
        ident["index"] == i
        and ident["n"] == n
        and ident["map"] == prev["map"] == older["map"] == new["map"]
        and layout.paired
        == measure["groups"]
        == new["groups"]
        == prev["groups"]
        == older["groups"]
        and new["parent"] == prev["parent"] == older["parent"]
        and all(
            int(new["widths"].get(str(k), 0)) == v for k, v in enumerate(layout.widths)
        ),
        "mispriced route",
    )
    consumers = (
        prev["parent"],
        older["candidate"],
        prev["candidate"],
        new["candidate"],
    )
    need(
        all(
            set(row) == profile.FIELDS and row["outputs"] == 4096 * n
            for row in consumers
        ),
        "wrong number of outputs",
    )
    readers = {
        arm: {k: row[k] for k in FIELDS}
        for arm, row in zip(ARMS, consumers, strict=True)
    }
    totals = measure["totals"].copy()
    producer = {
        k: {field: totals[k][field] - readers[k][field] for field in FIELDS}
        for k in traffic.LABELS
    }
    need(
        set(totals) == set(traffic.LABELS)
        and producer["v570"] == producer["v552"]
        and all(
            type(x) is int and x >= 0
            for values in producer.values()
            for x in values.values()
        )
        and producer["v570"]["issued"] - producer["v531"]["issued"] == layout.writer
        and producer["v570"]["global_input"] == producer["v531"]["global_input"],
        "wrong producer",
    )
    totals["v583"] = {k: readers["v583"][k] + producer["v570"][k] for k in FIELDS}
    need(
        totals["v583"]["issued"] - totals["v531"]["issued"] == limit.price(hits)
        and all(
            totals["v583"][k] == totals["v570"][k]
            for k in ("global_input", "global_output", "shared_read", "shared_write")
        ),
        "mixed resources",
    )
    return {
        "identity": ident,
        "totals": totals,
        "groups": layout.paired,
        "singles": layout.single,
        "tails": layout.tails,
        "writer": layout.writer,
        "upper": limit.upper(layout),
    }


def summary(rows):
    need(rows, "empty split")
    totals = {
        key: {k: sum(r["totals"][key][k] for r in rows) for k in FIELDS} for key in ARMS
    }
    rates = {}
    for key in traffic.LABELS:
        pairs = [
            (r["totals"][key]["issued"], r["totals"]["v583"]["issued"]) for r in rows
        ]
        rates[key] = {
            "delta": {k: totals["v583"][k] - totals[key][k] for k in FIELDS},
            "lower": sum(a > b for a, b in pairs),
            "equal": sum(a == b for a, b in pairs),
            "higher": [
                r["identity"]["index"]
                for r, (a, b) in zip(rows, pairs, strict=True)
                if b > a
            ],
        }
    return {
        "totals": totals,
        "comparisons": rates,
        "layers": len(rows),
        "pairs": sum(r["groups"] for r in rows),
        "singles": sum(r["singles"] for r in rows),
        "unique": len({r["identity"]["map"] for r in rows}),
    }


def perform(
    samples, reference, measured, expanded, original, protocol, current, earlier
):
    need(
        tuple(
            sha(encode(v) + b"\n")
            for v in (samples, reference, measured, expanded, original)
        )
        + (sha(protocol),)
        == PINS
        and not samples["grant"]
        and not samples["device"],
        "foreign route evidence",
    )
    _, now, before = old.model(current, earlier)
    cat, widths, differences, limit = catalogue(
        samples["rows"], reference["rows"], current["widths"]
    )
    plans = []
    for count, panel, measure in (
        (87, original, initial(current)),
        (159, expanded, measured),
    ):
        maps = [tuple(h) for v in panel for layer in v["blocks"] for h in layer]
        need(len(maps) == len(measure) == count, "changed launch count")
        plans.append(
            [
                reprice(i, row, h, now, before, cat, limit)
                for i, (row, h) in enumerate(zip(measure, maps, strict=True))
            ]
        )
    first, second = plans
    old_groups = {
        "primary": first[:9],
        "original": first[:66],
        "repeat": first[66:],
        "all": first,
    }
    fresh = {
        key: [r for r in second if r["identity"]["call"] in calls]
        for key, calls in traffic.GROUPS.items()
    }
    for panel, entries in ((old_groups, first), (fresh, second)):
        for name, field in (("distinct", "map"), ("ordered", "ids")):
            reduced = {}
            for rec in entries:
                reduced.setdefault(rec["identity"][field], rec)
            panel[name] = list(reduced.values())
    for i in range(24):
        fresh[f"call_{i}"] = [r for r in second if r["identity"]["call"] == i]
    need(
        [len(fresh[k]) for k in ("target", "overlap", "control", "concentration")]
        == [141, 18, 9, 9],
        "changed groups",
    )

    def record(values):
        return {k: summary(v) for k, v in values.items()}

    envelope = limit.assess()
    predicted = all(
        q["summary"].get("issued", 0) == (-3072 if i > 8 else 0)
        for i, q in enumerate(differences)
    )
    return {
        "original": record(old_groups),
        "expanded": record(fresh),
        "widths": widths,
        "against570": differences,
        "forecast": predicted,
        "deltas": list(limit.deltas),
        "bound": envelope,
        "panels": plans,
        "inputs": list(PINS),
        "device": False,
        "service": False,
        "grant": False,
        "g2": False,
        "throughput": None,
        "ttft": None,
    }
