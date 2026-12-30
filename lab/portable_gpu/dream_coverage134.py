"""Reconcile raw profiler launches before the lossy V131 projection.

A shape match is a comparability check, never proof that CUPTI did not
drop data. Archived per-seed order is useful for prompt kernels only.
"""

import json
import re
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_bias131 as bias
from .dream_match import need

trace = bias.trace
routes = bias.wire.routes
PROFILE = "b5e8fa52f0e04d220d8cf865bebefadde38bbaa5d6b24286dc9781ad9ebab8ff"
DRIVER = re.compile(r"cuLaunchKernel(?:Ex)?(?:_ptsz)?(?:_v[0-9]+)?")
HOST = {"cuda_runtime": trace.RUNTIME, "cuda_driver": DRIVER}


def inventory(raw, reference):
    """Read only the exact archive. Neither routes nor measured clocks are transferred."""
    need(type(raw) is bytes and sha(raw) == PROFILE, "wrong device archive")
    base = routes._reference(reference)
    need(base["profile"] == PROFILE, "unrelated reference")
    waves = base["waves"]
    counts = {}
    templates = {}
    observed = {}
    with ZipFile(BytesIO(raw)) as archive:
        for label in sorted(waves):
            seed = label.split("-")[0]
            panel = json.loads(archive.read(label + ".json"))
            symbols = panel["symbols"]
            shapes = trace.calls(waves[label])
            for shape, batch in zip(shapes, panel["batches"], strict=True):
                need(
                    all(batch[k] == v for k, v in shape.items()), "wrong profile marker"
                )
                if not shape["prompt"]:
                    continue
                key = shape_key(shape)
                seq = [symbols[idx] for _, _, idx in batch["events"]]
                fingerprint = stamp([sha(encode(item)) for item in seq])
                seen = observed.setdefault(seed, {})
                need(
                    seen.setdefault(key, fingerprint) == fingerprint,
                    "within-seed disagreement",
                )
                counts.setdefault(seed, Counter())[key] += 1
                templates.setdefault(key, seq)
    need(len(observed) == 2, "missing control seed")
    left, right = observed.values()
    common = sorted(left.keys() & right.keys())
    need(all(left[k] == right[k] for k in common), "cross-seed disagreement")
    sequence = left | right
    single = sorted(sequence.keys() - set(common))
    coverage = {seed: dict(sorted(c.items())) for seed, c in counts.items()}
    prompts = sum(c.total() for c in counts.values())
    amount = sum(c[k] * sequence[k]["count"] for c in counts.values() for k in c)
    return {
        "profile": PROFILE,
        "reference": sha(reference),
        "by_seed": coverage,
        "prompts": prompts,
        "kernels": amount,
        "sequences": sequence,
        "cross_seed": common,
        "single_seed": single,
        "cross_seed_markers": sum(c[k] for c in counts.values() for k in common),
        "decode_inferred": False,
        "event_loss_excluded": False,
    }, templates


def shape_key(shape):
    return f"{shape['prompt']}/{shape['logits']}"


def stamp(signatures):
    return {"count": len(signatures), "digest": sha(encode(signatures))}


def launches(events):
    """Collect all supported launches, including those with no surviving GPU event."""
    hosts = {}
    for e in events:
        category = e.get("cat")
        if category == "kernel":
            need(e.get("ph") == "X", "partial device activity")
        if category not in HOST:
            continue
        name = e["name"]
        if "launch" not in name.lower():
            continue
        need(
            e.get("ph") == "X" and HOST[category].fullmatch(name), "unsupported launch"
        )
        c = trace.natural(e["args"]["correlation"], True)
        group = hosts.setdefault(c, {})
        need(category not in group, "duplicate launch")
        left = trace.kernel._ns(e["ts"])
        duration = trace.natural(trace.kernel._ns(e["dur"]), True)
        group[category] = (left, left + duration, trace.natural(e["tid"]))
    return hosts


def clocks(windows, wall):
    """One unknown clock offset per session, bounded by *every* host enclosure."""
    low = high = None
    for (left, right, _), (_, start, begin, end, stop) in zip(
        windows, wall, strict=True
    ):
        need(
            trace.natural(start, True)
            <= trace.natural(begin)
            < trace.natural(end)
            <= trace.natural(stop),
            "clock order",
        )
        lo, hi = begin - left, end - right
        low = lo if low is None else max(low, lo)
        high = hi if high is None else min(high, hi)
    need(low is not None and low <= high, "inconsistent clock offset")
    return high - low


def pair(hosts, c, left, right, at):
    group = hosts.pop(c, None)
    need(group, "device event without launch")
    for start, end, _ in group.values():
        need(left <= start <= at and start < end <= right, "different launch marker")
    if len(group) == 2:
        a, b, tid = group["cuda_runtime"]
        x, y, thread = group["cuda_driver"]
        need(tid == thread and a <= x < y <= b, "ambiguous driver launch")
        return "nested"
    return next(iter(group))


def project(events, ref, label, bound, wall, catalog):
    """Apply before retaining V131 data. Keep only the proof, never the raw trace."""
    need(type(events) is list and 0 < len(events) <= 2_000_000, "trace extent")
    hosts = launches(events)
    data, sequence = bias.project(events)
    windows = trace._windows(data, ref, bound, label)
    width = clocks(windows, wall)
    signatures = {e[2]: h for e, h in zip(data["kernels"], sequence, strict=True)}
    # Missing edges are more specific than the resulting sequence drift.
    need(signatures.keys() <= hosts.keys(), "device event without launch")
    need(hosts.keys() <= signatures.keys(), "orphan launch")
    totals = Counter()
    prompts = Counter()
    checked = 0
    for shape, (left, right, rows), entry in zip(
        trace.calls(ref), windows, wall, strict=True
    ):
        need(
            entry[0] in data["spans"]
            and data["spans"][entry[0]] == [left, right - left],
            "different clock marker",
        )
        underlying = []
        for row in rows:
            at, _, c = row[:3]
            totals[pair(hosts, c, left, right, at)] += 1
            if len(row) != 8 or not trace.PROBE.match(row[5]):
                underlying.append(signatures[c])
        if shape["prompt"]:
            key = shape_key(shape)
            need(
                catalog["sequences"].get(key) == stamp(underlying),
                "unmatched prompt sequence",
            )
            checked += len(underlying)
            prompts[key] += 1
    need(
        not hosts and totals.total() == len(data["kernels"]),
        "orphan or unmarked launch",
    )
    return (
        data,
        sequence,
        {
            "launches": dict(totals),
            "prompts": dict(prompts),
            "checked": checked,
            "offset_slack_ns": width,
            "decode_sequence_verified": False,
            "event_loss_excluded": False,
        },
    )


CATALOG = "600b0ad7dc47393fa6c56587a28b5a80f088b5fa2efe22cf17ef7593e7a693a4"


def _pairs(pairs):
    # Reject duplicate keys and explicit loss reports anywhere in the export.
    data = routes.paired_watch._unique_pairs(pairs)
    for k, v in data.items():
        name = k.lower().replace("_", "").replace(" ", "")
        if "dropped" in name or "lostevents" in name or "overflow" in name:
            need(type(v) is int and v == 0, "reported trace loss")
    return data


def receipt(scope, label, step, raw, record, packets):
    """For the independent supervisor. Seal bytes before any event filtering."""
    need(type(raw) is bytes and 0 < len(raw) <= 512 << 20, "raw trace limit")
    base = bias.seal(scope, label, step, record, packets)
    return sha(encode([sha(Path(__file__).read_bytes()), CATALOG, base, sha(raw)]))


class Capture:
    """One external seal per pass. The previous collector and gates stay intact.

    Pass attach(torch) and save into V131 paired. The supervisor receives
    the original export *in private* with its compact record and packets.
    Only digests and counts leave the trusted process. No new entry point
    can start a model, training trial or server.
    """

    def __init__(self, scope, label, reference, catalog, retain):
        bias.device.evidence.check_scope(scope)
        need(
            type(catalog) is bytes and sha(catalog) == CATALOG and callable(retain),
            "unknown catalog or supervisor",
        )
        self.catalog = json.loads(catalog)
        self.ref = routes._reference(reference)["waves"][label]
        self.scope, self.label, self.retain = scope, label, retain
        self.pending = None
        self.proofs = []
        self.failed = False

    def attach(self, torch):
        from contextlib import contextmanager
        from types import SimpleNamespace

        @contextmanager
        def profile(**kwargs):
            with torch.profiler.profile(**kwargs) as session:

                def export(path):
                    need(not self.failed and self.pending is None, "unsealed export")
                    session.export_chrome_trace(path)
                    self.pending = bias.device.evidence.generation_bundle._read(
                        Path(path), 512 << 20
                    )

                yield SimpleNamespace(export_chrome_trace=export)

        return SimpleNamespace(
            cuda=torch.cuda,
            profiler=SimpleNamespace(
                profile=profile,
                ProfilerActivity=torch.profiler.ProfilerActivity,
                record_function=torch.profiler.record_function,
            ),
        )

    def save(self, step, role, record, packets):
        need(not self.failed, "failed capture is closed")
        self.failed = True
        raw, self.pending = self.pending, None
        need(
            type(step) is int
            and step == len(self.proofs) < len(bias.SCHEDULE)
            and role == bias.SCHEDULE[step],
            "pass order",
        )
        pin = receipt(self.scope, self.label, step, raw, record, packets)
        need(self.retain(step, role, raw, record, packets) == pin, "unsealed raw trace")
        item = bias.device.evidence._parse(record)
        bound = bias.ticket(self.scope, self.label, self.ref, item["inputs"], step)
        events = json.loads(raw, object_pairs_hook=_pairs)["traceEvents"]
        data, seq, proof = project(
            events, self.ref, self.label, bound, item["wall"], self.catalog
        )
        need(
            encode([data, seq]) == encode([item["trace"], item["sequence"]]),
            "projection drift",
        )
        self.proofs.append({"pin": pin, "role": role, **proof})
        self.failed = False
        return bias.seal(self.scope, self.label, step, record, packets)
