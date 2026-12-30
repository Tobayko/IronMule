"""Identify the Q4 calls, join the CPU maps by digest and keep the clocks separate."""

import json
from collections import Counter
from io import BytesIO
from zipfile import ZipFile

from ironmule import expert_profile, expert_tiles
from ironmule._experience_store import encode, sha

from . import dream_fragments477_memory as prior
from . import dream_support201 as routes
from . import dream_warp437_scope as window
from .dream_match import need

PLAN = "726d73d0045e57b23da4c6ba7c8f182b49025e9f128d17209ca670c7cf5b5b26"
COST = "36349d5a58c72f4c37bea8c1ce7a2b9c5dd65b8fb84550c83d03e745b9b805f2"
SEAL = "2d533422b6e4ff5f0a0a2234dbadfab99d01c92069cc8a952f94cf20423b6dfc"
old = window.SOURCE
same = prior.same
BASE = (
    "profile189.json",
    "reference.json",
    "device173.json",
    "positions.json",
    "transfer.json",
    "scope437.md",
    "exposure437.json",
    "exposure468.json",
    "report477.json",
    "report467.json",
)


def verify(raw):
    need(
        sha(raw["plan478.md"]) == PLAN and sha(raw["prices478.md"]) == COST,
        "changed hypothesis",
    )
    for k in BASE:
        same(sha(raw[k]), (prior.PINS | prior.INPUTS)[k])
    predecessor = json.loads(raw["lesson477.json"])
    same(sha(encode(predecessor)), SEAL)
    need(
        predecessor["next"] == "pause"
        and predecessor["trial"] == sha(raw["report477.json"])
        and not any(predecessor[x] for x in prior.p.plan.DENY)
        and not predecessor["report"]["structural_advance"]
        and predecessor["report"]["historical_55"]["exposed_ns"] == 0,
        "unresolved handoff",
    )
    return predecessor


def clock(batch, symbols, width):
    """Retain the two edges and all internal gaps, with each nanosecond assigned once."""
    verified = old.cost.account(batch, symbols)
    parts = Counter()
    end = 0
    q4 = 0
    target = "q4_j" + str(width)
    for position, (start, elapsed, idx) in enumerate(batch["events"]):
        parts["between" if position else "leading"] += start - end
        label, _ = old.cost.tag(symbols[idx])
        if label == "q4":
            name, grid, block = symbols[idx]
            shape = old.cost.SYMBOL.match(name)
            n = batch["prompt"]
            need(
                shape is not None
                and shape[2] == "12"
                and int(shape[3]) == width
                and shape[4] == "false"
                and shape[5] == ", true, false"
                and grid == [256 + (8 * n + width - 1) // width, 8, 1]
                and block == [32, 8, 1],
                "unrelated dispatch",
            )
            q4 += 1
            label = target
        parts[label] += elapsed
        end = start + elapsed
    parts["trailing"] = verified["span"] - end
    need(
        q4 == 39 and min(parts.values()) >= 0 and parts.total() == batch["span_ns"],
        "lost time",
    )
    same(parts[target], verified["clocks"]["q4"])
    same(
        sum(parts[k] for k in ("leading", "between", "trailing")),
        verified["clocks"]["uncovered"],
    )
    return dict(parts)


def combine(records):
    total = Counter()
    for r in records:
        total.update(r["ns"])
    elapsed = sum(r["span_ns"] for r in records)
    target = total["q4_j8"]
    need(total.total() == elapsed > 0, "invalid total")
    return {
        "markers": len(records),
        "ns": dict(total),
        "span_ns": elapsed,
        "scenario_removed": [target, elapsed],
        "scenario_half_time": [target, 2 * elapsed],
    }


def exposure(raw, profile):
    verify(raw)
    rows = old.inspect(profile, raw["reference.json"], raw["device173.json"])
    same(rows, json.loads(raw["profile189.json"]))
    earlier = window.analyze(raw)
    same(earlier, json.loads(raw["exposure437.json"]))
    waves = old.reader.cov.routes._reference(raw["reference.json"])["waves"]
    table = {}
    with ZipFile(BytesIO(profile)) as z:
        for label, ref in sorted(waves.items()):
            w = json.loads(z.read(label + ".json"))
            need(
                w["profiled"] == w["reference"] == ref["reference"]
                and all(x["correct"] is True for x in w["profiled"]),
                "changed reference",
            )
            for i, batch in enumerate(w["batches"]):
                if not batch["prompt"]:
                    continue
                parts = clock(batch, w["symbols"], ref["width"])
                table[label, i] = {
                    "label": label,
                    "index": i,
                    "width": batch["prompt"],
                    "tile": ref["width"],
                    "span_ns": batch["span_ns"],
                    "ns": parts,
                    "events": sha(encode(batch["events"])),
                }
    same(len(table), len(rows))
    records = []
    for row in rows:
        rec = table.pop((row["label"], row["index"]))
        same(
            {k: rec[k] for k in ("width", "span_ns", "events")},
            {k: row[k] for k in ("width", "span_ns", "events")},
        )
        same(
            sum(t[2] for t in row["roles"]["q4"]), rec["ns"]["q4_j" + str(rec["tile"])]
        )
        records.append(rec)
    full = combine(records)
    pair = combine([r for r in records if r["width"] == 110])
    for key in ("q4_j8", "q4_j16"):
        same(full["ns"][key], earlier["exposures"][key]["exposed_ns"])
    same(pair["scenario_removed"], [178307176, 588798118])
    same(full["span_ns"], 2952985686)
    return {
        "source": sha(profile),
        "all": full,
        "pair55": pair,
        "windows": records,
        "by_wave": {
            k: combine([r for r in records if r["label"] == k]) for k in sorted(waves)
        },
        "device_routing_available": False,
        "service_time": None,
        "idle_time": None,
        "clock": "historical_native_annotations",
    }


def observation(split, label, repeat, lengths, width, selection):
    counts = [list(expert_tiles.from_ranks(k)) for k in selection]
    need(all(sum(c) == 8 * sum(lengths) for c in counts), "wrong selection")
    return {
        "input": label,
        "repeat": repeat,
        "split": split,
        "lengths": lengths,
        "width": width,
        "layers": counts,
    }


def discovery(raw):
    verify(raw)
    proof = json.loads(raw["source201.json"])
    maps = routes.unpack(raw["ranks201.bin"], proof)
    for k in ("source201.json", "ranks201.bin"):
        same(sha(raw[k]), (prior.PINS | prior.INPUTS)[k])
    rows = []
    for case in proof["observations"]:
        key = tuple(case["key"])
        split = "discovery" if key[0] == "equal" else "check"
        lengths = [case["n"] // 2] * 2
        rows.append(
            observation(
                split,
                sha(encode(case["input"])),
                key[-1],
                lengths,
                case["tile"],
                maps[key],
            )
        )
    return {
        "schema": expert_profile.SCHEMA,
        "source": proof["archive"],
        "observations": rows,
    }


def evaluate(panel):
    data = encode(panel) + b"\n"
    return expert_profile.report(data, sha(data))


def match(profile, archive, raw):
    addresses, basis = routes.extract(routes.originals(archive))
    same(basis, json.loads(raw["source201.json"]))
    need(addresses == raw["ranks201.bin"], "changed CPU observations")
    return exposure(raw, profile)
