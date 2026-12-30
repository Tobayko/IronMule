"""Verify the frozen transport proof and distinguish emitted from scheduled order."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_lanes497_gate as screen
from . import dream_nibble517_gate as gate
from . import dream_nibble517_image as image
from . import dream_nibble518_monitor as monitor
from . import dream_nibble520_search as search
from .dream_match import need

LABELS = {
    b"cp.async.cg.shared.global": "X",
    b"cp.async.commit_group;": "C",
    b"cp.async.wait_group 0;": "W",
    b"ld.global.v4.u32": "H",
    b"bar.sync \t0;": "B",
    gate.DOTWORDS[0].encode(): "D",
    gate.DOTWORDS[1].encode(): "U",
}


def name(key):
    return "sass522" + monitor.name(key).removeprefix("sass517")


def instructions(a, stream, meta, receipt, prior):
    worker = receipt["step"]
    source = receipt["image"]
    need(
        type(prior) is bool
        and meta["section"] == image.section(a)
        and meta["unit"] == a.key
        and all(
            meta[k] == source[k]
            for k in ("bytes", "code", "registers", "stack", "frame")
        )
        and sha(encode(worker)) == receipt["seal"]
        and worker["stdout"] == sha(stream)
        and worker["stderr"] == sha(b"")
        and type(worker["status"]) is int
        and worker["status"] == 0
        and worker["children"] == []
        and worker["tag"] == (monitor.name if prior else name)(source["unit"]),
        "unbound address study",
    )
    return image.listing(meta, stream)


def ptx_order(a, ptx, after):
    need(
        type(ptx) is bytes and 0 < len(ptx) < 1 << 20 and type(after) is bool,
        "unknown source",
    )
    events = "".join(
        v for row in ptx.splitlines() for op, v in LABELS.items() if op in row
    )
    goal = ""
    for count in (4, 4, 5, 5) if a.program.paired else (5, 5):
        left = "X" * count + "C"
        goal += ("H" + left if after else left + "H") + "WB" + "DU" * 4 + "B"
    need(
        events == goal
        and sum(events.count(c) for c in "XCW") == ptx.count(b"cp.async.")
        and events.count("H") == ptx.count(b"ld.global.v4.")
        and events.count("B") == ptx.count(b"bar.sync")
        and ptx.count(b"mma.sync.") == events.count("D") * 2,
        "unexpected global read, barrier or tensor instruction",
    )
    return events


def placement(a, rows, observation):
    """The device assembler may move a read across a copy in either direction."""
    result = {}
    for path, loc in observation["body"]["loops"].items():
        body = rows[loc["start"] : loc["end"] + 1]
        copies = [i for i, row in enumerate(body) if row[1] == screen.COPY]
        n = 4 if path == "pair" else 5
        need(len(copies) == n * 2, "missing grouped copy")
        windows = observation["schedule"][path]["steps"]
        positions = []
        for i, v in enumerate(windows):
            group = copies[i * n : i * n + n]
            h = v["header"]
            positions.append(
                {
                    "header": h,
                    "first": group[0],
                    "last": group[-1],
                    "before": sum(x > h for x in group),
                    "lead": v["delta"],
                    "commit": v["commit"],
                    "first_use": v["span"],
                    "arithmetic": v["independent_arithmetic"],
                }
            )
        result[path] = positions
    need(len(result) == 1 + int(a.program.paired), "incomplete placement")
    return result


def compare(book, now, menu):
    need(
        sha(encode(book) + b"\n") == search.SOURCE
        and set(now) == set(book["details"]) == set(menu)
        and len(menu) == 128,
        "unmatched arms",
    )
    contrasts = {}
    counts = {}
    for key in ("single", "pair"):
        counters = {
            k: Counter()
            for k in (
                "lead",
                "order",
                "sites",
                "pressure",
                "late",
                "margin_sign",
                "first_use",
            )
        }
        for name in menu:
            prior = book["details"][name]
            if key not in prior["schedule"]:
                continue
            current = now[name]
            b = prior["schedule"][key]
            c = current["schedule"][key]
            base = gate.BASES[key][1]
            old = prior["body"]
            new = current["body"]
            delta = {
                "lead": c["lead"] - b["lead"],
                "order": b["order"] + " -> " + c["order"],
                "sites": new["loops"][key]["sites"] - old["loops"][key]["sites"],
                "pressure": new["registers"] - old["registers"],
                "late": c["late"] - b["late"],
                "margin_sign": str(int(b["lead"] >= base))
                + str(int(c["lead"] >= base)),
                "first_use": min(q["span"] for q in c["steps"])
                - min(q["span"] for q in b["steps"]),
            }
            contrasts.setdefault(name, {})[key] = delta
            for k, v in delta.items():
                counters[k][str(v)] += 1
        counts[key] = {k: dict(v) for k, v in counters.items()}
        need(
            sum(counters["lead"].values()) == (128 if key == "single" else 64),
            "missing intervention",
        )
    return {
        "by_action": contrasts,
        "histograms": counts,
        "device": False,
        "service": False,
        "grant": False,
    }
