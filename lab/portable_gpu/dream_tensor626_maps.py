"""Price a width-dependent reader without omitting producer or idle work."""

from ironmule._experience_store import encode, sha
from ironmule.expert_route_envelope import ReaderEnvelope
from ironmule.expert_seam_cost import Layout

from . import dream_coverage593_forecast as ledger
from . import dream_coverage596_priority as priority
from .dream_match import need
from .dream_pairs494_counters import same

FIELDS = ledger.FIELDS


def delta(new, old):
    return {k: new[k] - old[k] for k in FIELDS}


def prices(h, t):
    need(
        len(h) == len(t) == 17 and all(type(n) is int and n >= 0 for n in h),
        "wrong histogram",
    )
    return {k: sum(n * q[k] for n, q in zip(h, t, strict=True)) for k in FIELDS}


def inventory(observed, original):
    need(
        set(observed)
        == {("single" if i <= 8 else "pair") + str(i) for i in range(17)}
        | {"legacy" + str(i) for i in range(9)}
        and len(original) == 17,
        "incomplete reader",
    )
    initial = []
    candidate = []
    for i, inc in enumerate(original):
        need(inc["width"] == i, "misaligned width")
        old = inc["trial"]["summary"]
        q = observed[("single" if i <= 8 else "pair") + str(i)]
        recent = q["current"]
        charges = {k: old[k] for k in FIELDS}
        same(charges, q["before"])
        same(delta(recent, charges), q["change"])
        for sample in (old, recent):
            need(
                sample["outputs"] == 512 * i
                and sample["mma"] == 131072 * (1 + int(i > 8)) * int(i > 0)
                and sample["issued"]
                == sample["front"] + sample["loop"] + sample["tail"]
                and all(type(v) is int and v >= 0 for v in sample.values()),
                "unknown work",
            )
        folded = i in (1, 2)
        need(
            recent["loop"] - old["loop"] == (-41216 if folded else 0)
            and recent["fp32_fma"] - old["fp32_fma"] == (-524288 if folded else 0),
            "wrong repetition charge",
        )
        if folded:
            need(
                recent["issued"] < min(old["issued"], 151000),
                "missing narrow reduction",
            )
        if i <= 8:
            v = observed["legacy" + str(i)]
            need(
                v["current"]["loop"] == old["loop"]
                and v["current"]["fp32_fma"] == old["fp32_fma"]
                and all(v["change"][k] == 0 for k in FIELDS[3:]),
                "lost fallback",
            )
        initial.append(charges)
        candidate.append({k: recent[k] for k in FIELDS})
    route = ReaderEnvelope(
        tuple(
            new["issued"] - prior["issued"]
            for new, prior in zip(candidate, initial, strict=True)
        )
    )
    return initial, candidate, route


def account(hits, doc, index, tables):
    prev, new, route = tables
    layout = Layout.count(hits)
    p = doc["identity"]
    need(
        p["index"] == index
        and sha(encode(list(hits))) == p["map"]
        and p["n"] == layout.columns
        and (doc["groups"], doc["singles"], doc["tails"])
        == (layout.paired, layout.single, layout.tails),
        "different routing",
    )
    control = doc["totals"]["v583"]
    before = prices(layout.widths, prev)
    trial = prices(layout.widths, new)
    producer = delta(control, before)
    need(all(type(v) is int and v >= 0 for v in producer.values()), "negative writer")
    complete = {k: trial[k] + producer[k] for k in FIELDS}
    changes = delta(complete, control)
    count = sum(layout.widths[1:3])
    need(
        changes["issued"] == route.price(hits)
        and changes["global_input"] == changes["global_output"] == 0
        and changes["shared_read"] == -524288 * count
        and changes["shared_write"] == -73728 * count,
        "unpriced access",
    )
    return {
        "identity": p,
        "widths": list(layout.widths),
        "narrow": count,
        "writer": producer,
        "before": control,
        "after": complete,
        "change": changes,
    }


def subtotal(rows):
    need(len(rows) > 0, "no measurements")
    aggregate = {
        slot: {k: sum(row[slot][k] for row in rows) for k in FIELDS}
        for slot in ("before", "after", "change", "writer")
    }
    same(aggregate["change"], delta(aggregate["after"], aggregate["before"]))
    changes = [r["change"]["issued"] for r in rows]
    return aggregate | {
        "narrow": sum(r["narrow"] for r in rows),
        "layers": len(rows),
        "lower": sum(x < 0 for x in changes),
        "ties": changes.count(0),
        "higher": [
            r["identity"]["index"] for r, x in zip(rows, changes, strict=True) if x > 0
        ],
        "least": min(changes),
        "greatest": max(changes),
    }


def project(counter, old, profiles, panels, producer):
    need(
        type(panels) is tuple
        and len(panels) == 2
        and len(producer) == 159
        and profiles["target"] == [1, 2]
        and not any(counter[k] for k in ("device", "grant", "service")),
        "foreign selector",
    )
    tables = inventory(counter["outcomes"], old["widths"])
    result = {}
    passing = True
    for name, panel, measurements, expected in zip(
        ("original", "expanded"), panels, old["panels"], (87, 159), strict=True
    ):
        hits = [tuple(h) for group in panel for layer in group["blocks"] for h in layer]
        need(len(hits) == len(measurements) == expected, "lost observation")
        records = []
        for i, (h, prior) in enumerate(zip(hits, measurements, strict=True)):
            record = account(h, prior, i, tables)
            if name == "expanded":
                same(record["writer"], producer[i])
            records.append(record)
        partitions = priority.indices(name, measurements)
        required = profiles["panels"][name]
        need(set(partitions) == set(required) == set(old[name]), "missing split")
        summary = {}
        for label, idx in partitions.items():
            group = [records[i] for i in idx]
            reference = required[label]
            hist = [sum(v["widths"][j] for v in group) for j in range(17)]
            need(
                sha(encode(idx)) == reference["index"] and hist == reference["hist"],
                "different partition",
            )
            total = subtotal(group)
            same(total["before"], old[name][label]["totals"]["v583"])
            same(
                total["change"], delta(prices(hist, tables[1]), prices(hist, tables[0]))
            )
            summary[label] = total
        passing = passing and not summary["all"]["higher"]
        result[name] = {"records": records, "summary": summary}
    return result | {
        "controls": tables[0],
        "table": tables[1],
        "envelope": tables[2].report(),
        "metric": "issued_warp_instructions",
        "same_writer": True,
        "within_observed": passing,
        "grant": False,
        "service": False,
        "device": False,
        "ttft": None,
        "throughput": None,
    }
