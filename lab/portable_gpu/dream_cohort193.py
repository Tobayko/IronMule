"""One ordinal, one launch and one mapping in a private profiling pass."""

import json
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_dual183 as reader
from . import dream_position189 as positions
from .dream_match import need


def features(picks, tiles, width):
    """Derive the same work counts from the picks and the active tile spans."""
    n = len(picks)
    need(
        n > 0
        and type(width) is int
        and width in (8, 16)
        and all(
            len(row) == len(set(row)) == 8
            and all(type(e) is int and 0 <= e < 256 for e in row)
            for row in picks
        ),
        "invalid ranks",
    )
    chosen = Counter(e for row in picks for e in row)
    seen = Counter()
    active = 0
    for e, a, b, pad in tiles:
        need(
            all(type(x) is int for x in (e, a, b, pad))
            and 0 <= e < 256
            and 0 <= a <= b <= 8 * n
            and b - a <= width
            and pad == 0,
            "invalid extent",
        )
        if a != b:
            seen[e] += b - a
            active += 1
    need(
        chosen == seen
        and active == sum((c + width - 1) // width for c in chosen.values()),
        "different routing cost",
    )
    return {
        "active": active,
        "experts": len(chosen),
        "pairs": sum(c * (c - 1) // 2 for c in seen.values()),
        "peak": max(chosen.values()),
        "unused_columns": active * width - 8 * n,
    }


def route_rows(packet, n, width, key):
    decoded = reader.dual.decode(packet, n, width, key)
    cells, tables, _, picks = decoded
    rows = []
    for row in reader.dual.compare(decoded):
        need(
            row["table_matches"]
            and row["scatter_matches"]
            and row["changed_rows"] == 0,
            "different up and down selections",
        )
        j = 2 * row["layer"]
        stats = [
            features(picks[i].tolist(), tables[i].tolist(), width) for i in (j, j + 1)
        ]
        need(stats[0] == stats[1], "inconsistent maps")
        rows.append({"cost": stats[0], "up": row["up"], "down": row["down"]})
    # Exclude only the per-pass ticket. Require the remaining bytes to agree
    # across observed passes, even if a permutation preserves all statistics.
    return rows, sha(cells[:, :8].tobytes() + cells[:, 16:].tobytes())


def events(raw, key, track):
    doc = json.loads(raw, object_pairs_hook=reader.edges.fields)
    need(
        set(doc) == {"traceEvents"} and type(doc["traceEvents"]) is list,
        "unexpected trace envelope",
    )
    marker = None
    names = {}
    for e in doc["traceEvents"]:
        need(
            type(e) is dict
            and type(e.get("name")) is str
            and type(e.get("cat")) is str,
            "malformed event",
        )
        category = e["cat"]
        keys = {"ph", "cat", "ts", "dur", "name"}
        if category != "kernel":
            keys.update(("pid", "tid"))
        if category != "user_annotation":
            keys.add("args")
            fields = {"correlation"}
            if category == "kernel":
                fields.update(("device", "context", "stream", "grid", "block"))
            need(
                type(e.get("args")) is dict and set(e["args"]) == fields,
                "undocumented fields",
            )
        need(set(e) == keys, "undocumented event")
        need(e["ph"] == "X", "partial event")
        if category == "kernel":
            args = e["args"]
            need(
                all(type(args[k]) is int for k in ("device", "context", "stream"))
                and (args["device"], args["context"], args["stream"]) == track[:3],
                "unbound device track",
            )
            c = args["correlation"]
            need(c not in names, "duplicate kernel")
            names[c] = e["name"]
        else:
            need(
                type(e.get("pid")) is int
                and type(e.get("tid")) is int
                and (e["pid"], e["tid"]) == track[3:],
                "unbound host track",
            )
            if category == "user_annotation":
                need(
                    marker is None and e["name"] == reader.PREFIX + key,
                    "foreign marker",
                )
                marker = e
            else:
                need(
                    category in reader.cov.HOST
                    and reader.cov.HOST[category].fullmatch(e["name"]),
                    "unaccounted activity",
                )
    need(marker is not None, "missing marker")
    projected, _ = reader.edges.bias.project(doc["traceEvents"])
    return projected["kernels"], names, reader.date_ns(marker["ts"])


def join(series, key, raw, packet, validated, track):
    """Run after mandatory V183 edge, layout and pass validation on these bytes."""
    need(
        sha(raw) == validated["raw"] and sha(packet) == validated["payload"],
        "foreign raw observation",
    )
    kernels, names, left = events(raw, key, track)
    shape = series.ref["full_shapes"][series.index]
    template = series.template
    parts = reader.layout(template, series.n, series.width)
    slots = []
    base = []
    snapshots = []
    for start, length, c, *_ in kernels:
        if names[c].startswith("void im181_snapshot<"):
            need(
                slots
                and len(snapshots) < len(slots)
                and names[c].startswith(f"void im181_snapshot<{len(snapshots)}>("),
                "unbound observer",
            )
            snapshots.append([c, start - left, length])
            continue
        i = len(base)
        if parts.get(i, "").endswith("_matrix"):
            slots.append([c, start - left, length])
        base.append([start - left, length, i])
    need(
        len(slots) == 78
        and len(snapshots) == 78 * int(bool(packet))
        and len(base) == len(template),
        "incomplete projection",
    )
    batch = {**shape, "span_ns": validated["span_ns"], "events": base}
    clock = positions.extract(batch, template, series.width)
    observer = sum(s[2] for s in snapshots)
    original = validated["partition_ns"]
    need(
        observer == original.get("observer", 0)
        and clock["gap_ns"] == observer + original["unassigned"],
        "observer double charge",
    )
    # In the compressed *list* the observer is absent. Its time must remain
    # separate from both ordinary kernels and unassigned time.
    clock["gap_ns"] -= observer
    clock["observer_ns"] = observer
    for role in ("q4", "q5"):
        for i, part in enumerate(("map", "quantize", "matrix")):
            need(
                sum(t[i] for t in clock["roles"][role]) == original[role + "_" + part],
                "cost boundary drift",
            )
    rows, identity = (
        route_rows(packet, series.n, series.width, key) if packet else ([], None)
    )
    links = []
    for layer in range(39):
        t = {k: v[layer] for k, v in clock["roles"].items()}
        i = 2 * layer
        need(
            [s[2] for s in slots[i : i + 2]] == [t["q4"][2], t["q5"][2]], "wrong matrix"
        )
        link = [
            validated["raw"],
            validated["payload"],
            key,
            layer,
            slots[i : i + 2],
            snapshots[i : i + 2],
            t,
        ]
        if packet:
            link.append(rows[layer])
        links.append(sha(encode(link)))
    return {
        "clock": clock,
        "links": links,
        "costs": [r["cost"] for r in rows],
        "snapshot_ns": [s[2] for s in snapshots],
        "identity": identity,
    }
