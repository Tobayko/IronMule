"""Descriptive comparison only: CUPTI kernel events versus isolated graph medians."""

from collections import Counter
from io import BytesIO
from statistics import median
from zipfile import ZipFile

from ironmule._experience_store import DIGEST, sha

from . import dream_cost119 as costs
from . import dream_estimate122 as model
from .dream_match import need

panel = model.panel
CAPTURE = costs.prior.CAPTURE


def inspect_devices(paths, capture):
    """Private recheck, separate from the portable clock stream."""
    need(set(paths) == set(panel.ALL) and sha(capture) == CAPTURE, "wrong panel set")
    with ZipFile(BytesIO(capture)) as z:
        gpu = panel.source.PARSE(z.read("scope.json"))["hardware"]
    seen = set()
    drivers = Counter()
    for pin, path in paths.items():
        data = panel.source.pinned(path, pin, 32 << 20)
        with ZipFile(BytesIO(data)) as archive:
            h = panel.source.PARSE(archive.read("receipt.json"))["hardware"]
        need(
            h["gpu"] == gpu["gpu"] == "NVIDIA RTX A6000"
            and h["cc"] == gpu["cc"] == "8.6"
            and DIGEST.fullmatch(h["device_sha256"])
            and h["device_sha256"] not in seen,
            "hardware evidence",
        )
        seen.add(h["device_sha256"])
        drivers[h["driver"]] += 1
    need(DIGEST.fullmatch(gpu["device_sha256"]), "missing capture device")
    return {
        "capture_driver": gpu["driver"],
        "drivers": dict(drivers),
        "devices": len(seen),
        "overlap": gpu["device_sha256"] in seen,
        "architecture_transfer": False,
    }


def window(values, low, high):
    need(values and 0 < low <= high and all(v > 0 for v in values), "invalid range")
    return {
        "below": sum(v < low for v in values),
        "inside": sum(low <= v <= high for v in values),
        "above": sum(v > high for v in values),
    }


def clocks(batch, symbols, ref):
    n = ref["width"]
    need(
        n in panel.geometry.panel.LENGTHS
        and batch["prompt"] == n
        and batch["decode"] == 0
        and batch["logits"] == ref["outputs"]
        and batch["span_ns"] == ref["span"],
        "wrong batch",
    )
    values = []
    for _, length, idx in batch["events"]:
        sym, grid, block = symbols[idx]
        if costs.tag(symbols[idx])[0] != "q4":
            continue
        need(
            sym.startswith(costs.prior.device.SPECIALIZATIONS["q4_matrix"][0])
            and grid == [256 + n, 8, 1]
            and block == [32, 8, 1],
            "unmatched J8",
        )
        values.append(length)
    need(
        len(values) == 39 and sum(values) == ref["clocks"]["q4"],
        "incomplete matrix times",
    )
    return values


def compare(capture, stream):
    need(sha(capture) == CAPTURE, "foreign profile")
    refs = costs.audit(capture, costs.prior.audit(capture))["rows"]
    data = model.read(stream)
    table = {}
    excluded = 0
    with ZipFile(BytesIO(capture)) as z:
        files = {}
        for ref in refs:
            n = ref["width"]
            if n == 298:
                excluded += 1
                continue
            key = f"{ref['seed']}-{ref['wave']}.json"
            if key not in files:
                files[key] = panel.source.PARSE(z.read(key))
            d = files[key]
            i = ref["ordinal"]
            vals = clocks(d["batches"][i], d["symbols"], ref)
            table.setdefault(n, []).append((ref["seed"], ref["wave"], i, vals))
    need(
        excluded == 6 and set(table) == set(panel.geometry.panel.LENGTHS),
        "unmatched shapes",
    )
    groups = {}
    for n, markers in table.items():
        bank = [
            row["us"] for row in data if row["n"] == n and row["arm"] in ("A", "AA")
        ]
        # Keep exact binary32 values as multiples of microseconds, compare in ns.
        series = [1000 * t for triple in bank for t in triple]
        low, high = min(series), max(series)
        rows = [
            {
                "seed": seed,
                "wave": wave,
                "ordinal": i,
                "min_ns": min(v),
                "max_ns": max(v),
                "total_ns": sum(v),
                "median_ns": median(v),
                "events": window(v, low, high),
            }
            for seed, wave, i, v in markers
        ]
        by_seed = {
            str(seed): window(
                [r["median_ns"] for r in rows if r["seed"] == seed], low, high
            )
            for seed in sorted({r["seed"] for r in rows})
        }
        medians = [r["median_ns"] for r in rows]
        groups[str(n)] = {
            "records": rows,
            "series": len(series),
            "low_ns": low,
            "high_ns": high,
            "median_ns": median(medians),
            "by_seed": by_seed,
            "markers": window(medians, low, high),
            "events": window([x for *_, v in markers for x in v], low, high),
        }
    return dict(
        groups=groups,
        source=CAPTURE,
        stream=model.STREAM,
        excluded_j16=excluded,
        unmatched_panel_width=29,
        matched_clock=False,
        matched_routes=False,
        retrospective=True,
        service_transfer=None,
        cause_confirmed=False,
        timing_forecast=None,
        next="pause",
        **panel.geometry.history.p.plan.DENY,
    )
