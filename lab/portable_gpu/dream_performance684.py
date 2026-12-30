"""Reopen the original 35B trace. Keep marker time, logical work and HTTP distinct."""

import json
from collections import Counter
from io import BytesIO
from zipfile import ZipFile

from ironmule import critical_path as timing
from ironmule import performance_work as geometry
from ironmule import resource_roofline as roof
from ironmule._experience_store import encode, sha
from ironmule_product import hardware_profile

from . import dream_cost119 as inventory
from . import dream_pairs478_profile as previous
from . import profile_dream as profile
from .dream_match import need
from .dream_pairs494_counters import same

PLAN = "02ae3e6eeda3b01e500a806bd524260b8eca7d8ed7927fe753d7b4442ae92749"
DENY = {
    "approved": False,
    "g2": False,
    "serving_authorized": False,
    "launch_authorized": False,
    "measured_gain": None,
}
FIELDS = (
    "wall_ns",
    "events",
    "work_ns",
    "union_ns",
    "uncovered_ns",
    "concurrent_ns",
    "duplicate_ns",
    "parallel_families_ns",
)
PROJECTION = geometry.Projection(2048, 512, 2, "Q4_K", 256, 8)


def family(symbol, phase):
    name = symbol[0]
    if phase == "prefill":
        group, _ = inventory.tag(symbol)
        if group in ("q4", "q5"):
            return group + "_j" + inventory.SYMBOL.match(name)[3]
        if group != "other":
            return group
    if "gated_delta_net" in name:
        return "gdn"
    if "flash_attn" in name:
        return "attention"
    return profile._family(name)


def clock(batch, symbols, phase):
    need(
        phase == profile._phase(batch) and phase in ("prefill", "decode"),
        "changed shape class",
    )
    labels = {}
    spans = []
    for start, duration, key in batch["events"]:
        if key not in labels:
            labels[key] = family(symbols[key], phase)
        spans.append(timing.Span(labels[key], "gpu", start, start + duration))
    counts = Counter(x.family for x in spans)
    totals = timing.occupancy(batch["span_ns"], spans)
    if phase == "prefill":
        target = [key for key in counts if key.startswith("q4_j")]
        need(
            len(target) == 1
            and counts[target[0]] == 39
            and totals["duplicate_ns"] == 0,
            "unbound launches",
        )
        profile_parts = previous.clock(batch, symbols, int(target[0][4:]))
        same(profile_parts[target[0]], totals["families"][target[0]]["exclusive_ns"])
    return {
        "phase": phase,
        "tokens": batch["prompt"] or batch["decode"],
        "logits": batch["logits"],
        "timing": totals,
        "counts": dict(counts),
        "observations": sha(encode(batch["events"])),
    }


def summarize(rows):
    need(0 < len(rows) <= 152, "invalid scope")
    totals = Counter()
    counts = Counter()
    exclusive = Counter()
    covered = Counter()
    for row in rows:
        rec = row["timing"]
        totals.update({k: rec[k] for k in FIELDS})
        counts.update(row["counts"])
        for k, r in rec["families"].items():
            exclusive[k] += r["exclusive_ns"]
            covered[k] += r["covered_ns"]
    need(
        counts.total() == totals["events"]
        and totals["union_ns"] + totals["uncovered_ns"] == totals["wall_ns"]
        and totals["work_ns"] - totals["duplicate_ns"]
        == totals["union_ns"]
        == exclusive.total() + totals["parallel_families_ns"],
        "clock sum",
    )
    return {
        "calls": len(rows),
        "totals": dict(totals),
        "exclusive_ns": dict(exclusive),
        "covered_ns": dict(covered),
        "counts": dict(counts),
        "largest_gap_ns": max(x["timing"]["longest_uncovered_ns"] for x in rows),
    }


def estimate(rows, model, device, bandwidth, source):
    """No GPU routing was recorded. Bound one cold read of active weights only."""
    low = high = work = elapsed = 0
    for row in rows:
        need(
            row["phase"] == "prefill" and row["tokens"] == 110 and row["logits"] == 2,
            "wrong population",
        )
        inputs = geometry.Batch(model, row["observations"], ((55, 0, False),) * 2)
        fields = PROJECTION.profile(inputs)
        n = row["counts"]["q4_j8"]
        low += fields["active_bytes_range"][0] * n
        high += fields["active_bytes_range"][1] * n
        work += fields["logical_ops"] * n
        elapsed += row["timing"]["families"]["q4_j8"]["exclusive_ns"]
    scenarios = {}
    for name, value in (("fewest", low), ("most", high)):
        scope = sha(encode([row["observations"] for row in rows]))
        rate = roof.Rate(device, "dram", "bytes", "nominal", bandwidth, source)
        demand = roof.Demand(
            scope,
            sha(encode(["q4_j8", source])),
            "conditional",
            geometry.OPS,
            work,
            value,
            None,
            None,
            None,
        )
        scenarios[name] = roof.assess(
            demand, (rate,), device=device, elapsed_ns=elapsed
        )
    return {
        "logical_ops": work,
        "logical_ops_per_s": work * roof.NS / elapsed,
        "assumption": "one cold read per active weight, no other traffic",
        "weight_bytes": [low, high],
        "nominal_byte_capacity": bandwidth * elapsed // roof.NS,
        "measured_dram_bytes": None,
        "measured_cache_hits": None,
        "active_gpu_experts": None,
        "scenarios": scenarios,
    }


def order(summary, field):
    record = summary[field]
    return sorted(record, key=lambda k: (-record[k], k))


def discover(rows):
    need(rows and all(x["seed"] == 44021 for x in rows), "test leakage")
    baseline = summarize(rows)
    return {
        "available": sorted(baseline["counts"]),
        "frequency": order(baseline, "counts")[0],
        "exposure": order(baseline, "exclusive_ns")[0],
        "source": sha(encode(rows)),
    }


def evaluate(rows, choice):
    need(rows and all(x["seed"] == 44117 for x in rows), "training overlap")
    target = summarize(rows)
    costs = target["exclusive_ns"]
    pool = choice["available"]
    best = max(costs.values())
    observed = {k: costs.get(choice[k], 0) for k in ("frequency", "exposure")}
    observed["uniform"] = sum(costs.get(k, 0) for k in pool) / len(pool)
    return {
        "choice": choice,
        "captured_ns": observed,
        "regret_ns": {k: best - v for k, v in observed.items()},
        "maximum_exclusive_ns": best,
        "wall_ns": target["totals"]["wall_ns"],
        "eligible": False,
    }


def replay(raw):
    old = profile.analyze_20261221(raw)
    projection = []
    with ZipFile(BytesIO(raw)) as z:
        scope = json.loads(z.read("scope.json"))
        for name, wave in old["waves"].items():
            seed = int(name.split("-", 1)[0])
            data = json.loads(z.read(name + ".json"))
            same(data["outside"], {"count": 0, "duration_ns": 0})
            records = []
            for i, b in enumerate(data["batches"]):
                if b["prompt"] == 110:
                    previous.window.paired_shape(data["lengths"], b, (55, 55))
                row = clock(b, data["symbols"], profile._phase(b))
                records.append(row | {"wave": name, "seed": seed, "index": i})
            for phase, ref in wave["phases"].items():
                group = summarize([r for r in records if r["phase"] == phase])
                totals = group["totals"]
                same(
                    [
                        group["calls"],
                        totals["events"],
                        totals["union_ns"],
                        totals["work_ns"],
                    ],
                    [ref["batches"], ref["kernels"], ref["union_ns"], ref["sum_ns"]],
                )
            projection.extend(records)
    whole = summarize(projection)
    same(whole["totals"]["events"], 369399)
    phases = {}
    tests = {}
    for phase in ("prefill", "decode"):
        rows = [r for r in projection if r["phase"] == phase]
        phases[phase] = summarize(rows)
        choice = discover([r for r in rows if r["seed"] == 44021])
        tests[phase] = evaluate([r for r in rows if r["seed"] == 44117], choice)
    subset = [r for r in projection if r["phase"] == "prefill" and r["tokens"] == 110]
    pair = summarize(subset)
    size = pair["totals"]["wall_ns"]
    matrix = pair["exclusive_ns"]["q4_j8"]
    same((len(subset), matrix, size), (12, 178307176, 588798118))
    need(
        whole["totals"]["wall_ns"] == 2952985686 + 1599705288
        and phases["prefill"]["totals"]["wall_ns"] == 2952985686,
        "window extent",
    )
    name = scope["hardware"]["gpu"]
    capacity = hardware_profile.bandwidth_gb_s(name)
    need(capacity == 768, "different device specification")
    forecast = estimate(
        subset,
        scope["model"],
        sha(encode(scope["hardware"])),
        int(capacity * roof.NS),
        sha(encode(["hardware_profile.bandwidth_gb_s", name, capacity])),
    )
    return dict(
        basis=sha(raw),
        device=sha(encode(scope["hardware"])),
        scope=old["scope_sha256"],
        model=scope["model"],
        observations=sha(encode(projection)),
        whole=whole,
        phases=phases,
        pair55=pair,
        serial=timing.amdahl(size, matrix),
        resource=forecast,
        previous=old["next_investigation"],
        held=tests,
        clock="synchronized_native_markers",
        http_ns=None,
        actual_critical_path=None,
        **DENY,
    ), projection
