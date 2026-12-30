"""One marked prompt only. Validate raw launch edges before projecting route data.

This offline diagnostic cannot qualify an inference run. Every control retains
the original full kernel sequence. No other observer or decode launches fit.
"""

import json
from collections import Counter

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_dual182 as dual
from . import dream_edges155 as edges
from .dream_match import need

cov = edges.cov
steps = edges.bias.SCHEDULE
date_ns = cov.trace.kernel._ns
PREFIX = "ironmule.dual181."


def pattern(n, width):
    nt = 256 + (8 * n + width - 1) // width
    for role in range(2):
        yield ("void mm_ids_helper<8>(", [256, 1, 1], [32, 1, 1])
        mode = ("true", "false")[role]
        yield (
            f"void quantize_mmq_q8_1<(mmq_q8_1_ds_layout)1, {mode}>(",
            [n, 4, 1] if not role else [8 * n, 1, 1],
            [128, 1, 1],
        )
        yield (
            f"void mul_mat_q<(ggml_type){12 + role}, {width}, false, (ggml_prec)30, {mode}, false>(",
            [nt, 8, 1] if not role else [16 * nt, 1, 1],
            [32, 8, 1],
        )


def layout(sequence, n, width):
    """Match both chains and exact preparation types, not just launch dimensions."""
    starts = [i for i, (name, _, _) in enumerate(sequence) if "mm_ids_helper" in name]
    need(len(starts) == dual.PROJECTIONS, "missing expert mapper")
    chain = list(pattern(n, width))
    parts = {}
    for i in starts[::2]:
        need(i + 6 <= len(sequence), "truncated chain")
        for j, (prefix, grid, block) in enumerate(chain):
            symbol = sequence[i + j]
            need(
                i + j not in parts
                and symbol[0].startswith(prefix)
                and encode(symbol[1:]) == encode([grid, block]),
                "incompatible expert chain",
            )
            parts[i + j] = (
                ("q4", "q5")[j // 3] + "_" + ("map", "quantize", "matrix")[j % 3]
            )
    need(
        all(
            i in parts
            for i, (name, _, _) in enumerate(sequence)
            if any(
                s in name
                for s in ("mul_mat_q<(ggml_type)12,", "mul_mat_q<(ggml_type)13,")
            )
        ),
        "foreign expert launch",
    )
    return parts


def archive(raw, reference):
    catalog, templates = cov.inventory(raw, reference)
    waves = cov.routes._reference(reference)["waves"]
    result = {}
    for ref in waves.values():
        for shape in cov.trace.calls(ref):
            if not shape["prompt"]:
                continue
            k = cov.shape_key(shape)
            seq = templates[k]
            parts = layout(seq, shape["prompt"], ref["width"])
            proof = {
                "positions": sha(encode({str(i): p for i, p in parts.items()})),
                "width": ref["width"],
                "sequence": sha(encode(seq)),
            }
            need(result.setdefault(k, proof) == proof, "ambiguous projection")
    return {
        "by_shape": result,
        "prompts": catalog["prompts"],
        "kernels": catalog["kernels"],
        "pairs": catalog["prompts"] * dual.PAIRS,
        "routing_observed": False,
    }


def inspect(raw, packet, key, n, width, template, armed):
    need(
        type(raw) is bytes
        and 0 < len(raw) < 64 << 20
        and type(packet) is bytes
        and type(armed) is bool
        and type(key) is str
        and DIGEST.fullmatch(key),
        "invalid pass",
    )
    events = json.loads(raw, object_pairs_hook=edges.fields)["traceEvents"]
    need(type(events) is list and 0 < len(events) < 200000, "event budget")
    hosts, details = edges._edges(events)
    trace, _ = edges.bias.project(events)
    markers = [
        e
        for e in events
        if e["cat"] == "user_annotation" and e["name"].startswith(PREFIX)
    ]
    need(
        len(markers) == 1
        and markers[0]["ph"] == "X"
        and markers[0]["name"] == PREFIX + key,
        "marker identity",
    )
    left = date_ns(markers[0]["ts"])
    right = left + date_ns(markers[0]["dur"])
    signatures = {
        e["args"]["correlation"]: [e["name"], e["args"]["grid"], e["args"]["block"]]
        for e in events
        if e["cat"] == "kernel"
    }
    parts = layout(template, n, width)
    next_kernel = ordinal = 0
    last = host_end = left
    totals = Counter()
    base = []
    snapshots = []
    track = None
    pending = False
    for start, length, c, context, stream, *_ in trace["kernels"]:
        need(
            left <= last <= start < start + length <= right,
            "overlap or unrelated activity",
        )
        last = start + length
        need(
            cov.pair(hosts, c, left, right, start) in ("cuda_runtime", "nested"),
            "missing runtime edge",
        )
        layers = details.pop(c)
        runtime = layers["cuda_runtime"]
        need(
            all(v[1:] == runtime[1:] for v in layers.values()), "mixed host identities"
        )
        group = (context, stream, *runtime[1:])
        need(track in (None, group), "wrong stream or thread")
        track = group
        symbol = signatures[c]
        if pending:
            need(
                symbol[0].startswith(f"void im181_snapshot<{ordinal}>(")
                and encode(symbol[1:]) == encode([[32, 1, 1], [128, 1, 1]]),
                "unmatched witness",
            )
            snapshots.append([next_kernel, symbol, layers, group])
            totals["observer"] += length
            pending = False
            ordinal += 1
        else:
            need(
                next_kernel < len(template)
                and encode(symbol) == encode(template[next_kernel]),
                "underlying launch drift",
            )
            base.append([symbol, layers, group])
            part = parts.get(next_kernel, "other")
            totals[part] += length
            next_kernel += 1
            pending = armed and part.endswith("_matrix")
    # Replay API order independently, including unrelated launches inside the marker.
    times = {
        e["args"]["correlation"]: (date_ns(e["ts"]), date_ns(e["dur"]))
        for e in events
        if e["cat"] == "cuda_runtime" and cov.HOST["cuda_runtime"].fullmatch(e["name"])
    }
    for _, _, c, *_ in trace["kernels"]:
        begin, duration = times[c]
        need(begin >= host_end, "reversed host launches")
        host_end = begin + duration
    need(
        not pending
        and next_kernel == len(template)
        and not hosts
        and not details
        and ordinal == (78 if armed else 0)
        and bool(packet) == armed,
        "incomplete prompt",
    )
    routes = dual.unpack(packet, n, width, key) if armed else []
    totals["unassigned"] = right - left - sum(totals.values())
    need(totals["unassigned"] >= 0, "double charging")
    return {
        "span_ns": right - left,
        "partition_ns": dict(totals),
        "body": sha(encode(base)),
        "snapshots": sha(encode(snapshots)),
        "routing": sha(encode([s["routing"] for s in routes])),
        "raw": sha(raw),
        "payload": sha(packet),
    }


class Series:
    """One fresh challenge and one submitted prompt ID per six-pass diagnostic."""

    def __init__(self, profile, reference, label, index, challenge, inputs):
        need(
            type(challenge) is str
            and DIGEST.fullmatch(challenge)
            and challenge != "0" * 64,
            "missing challenge",
        )
        _, templates = cov.inventory(profile, reference)
        self.ref = cov.routes._reference(reference)["waves"][label]
        self.label = label
        self.index = index
        self.binding = edges.bias.device.evidence.fingerprints(
            challenge, label, self.ref, inputs
        )
        need(
            type(index) is int and 0 <= index < len(cov.trace.calls(self.ref)),
            "marker ordinal",
        )
        shape = self.ref["full_shapes"][index]
        self.n = shape["prompt"]
        need(self.n > 0 and not shape["decode"], "no prompt")
        self.width = self.ref["width"]
        self.template = templates[cov.shape_key(shape)]
        self.proofs = []
        self.closed = False

    def key(self):
        i = len(self.proofs)
        need(not self.closed and i < 6, "closed session")
        bound = sha(encode([self.binding, i, steps[i]]))
        return dual.ticket(bound, self.label, self.index, self.ref)

    def add(self, role, raw, packet):
        key = self.key()
        self.closed = True
        need(role == steps[len(self.proofs)], "unexpected order")
        proof = inspect(
            raw, packet, key, self.n, self.width, self.template, role == "B"
        )
        if self.proofs:
            need(self.proofs[0]["body"] == proof["body"], "underlying API changed")
        if len(self.proofs) == 3:
            need(
                all(proof[k] == self.proofs[1][k] for k in ("snapshots", "routing")),
                "unstable witness",
            )
        self.proofs.append(proof)
        self.closed = False

    def finish(self):
        need(not self.closed, "closed session")
        self.closed = True
        need(
            len(self.proofs) == 6 and len({p["raw"] for p in self.proofs}) == 6,
            "incomplete session",
        )
        return {
            "passes": self.proofs.copy(),
            "serving": False,
            "event_loss_excluded": False,
            "device_row_identity": None,
            "performance_qualified": False,
        }
