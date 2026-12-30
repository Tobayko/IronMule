"""Bind the producer stores, both consumers, CUDA timing and finite outputs.

A sealed offline diagnostic assumes an independent supervisor. No private
backend, fresh device, executed GPU or provenance is inferred from bytes.
"""

from dataclasses import dataclass

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_framing194 as frame
from . import dream_observe205 as timeline
from .dream_match import need

reader = frame.reader
dual = reader.dual
VOCAB = 248320


def geometry(n, width, outputs):
    need(
        type(n) is int
        and type(width) is int
        and type(outputs) is int
        and width in (8, 16)
        and outputs in (1, 2)
        and outputs < n <= 298,
        "invalid projection shape",
    )
    return dual.PAIRS * (16 + 8 * n) * 4


def split(raw, n, width, outputs):
    size = geometry(n, width, outputs)
    need(
        type(raw) is bytes
        and len(raw) == dual.PROJECTIONS * dual.words(n, width) * 4 + size,
        "incomplete capture",
    )
    return raw[:-size], raw[-size:]


def decode(raw, n, width, outputs, key):
    size = geometry(n, width, outputs)
    need(
        type(raw) is bytes and len(raw) == size and frame.valid(key),
        "producer size or ticket",
    )
    words = 16 + 8 * n
    records = np.frombuffer(raw, "<u4").reshape(dual.PAIRS, words)
    head = np.array([0x494D00CE, 0, n, width, outputs, 256, 8, words], dtype="<u4")
    for layer, row in enumerate(records):
        head[1] = layer
        need(
            np.array_equal(row[:8], head) and row[8:16].tobytes() == bytes.fromhex(key),
            "producer identity",
        )
    stamps = records[:, 16:]
    # The low byte is the winner. Every other bit is determined by the
    # expected destination, including layer, physical row and top-eight rank.
    expected = (
        0x54000000
        + np.arange(dual.PAIRS, dtype=np.uint32)[:, None] * 2**20
        + np.arange(8 * n, dtype=np.uint32)[None, :] * 256
    )
    need(np.array_equal(stamps & 0xFFFFFF00, expected), "misplaced winner")
    picks = stamps.astype(np.uint8).reshape(dual.PAIRS, n, 8)
    need(np.all(np.diff(np.sort(picks, axis=-1), axis=-1) > 0), "duplicate winner")
    return picks


def compare(raw, n, width, outputs, key):
    consumers, producer = split(raw, n, width, outputs)
    selected = decode(producer, n, width, outputs, key)
    routes = dual.decode(consumers, n, width, key)
    need(
        np.array_equal(selected, routes[-1][::2])
        and np.array_equal(selected, routes[-1][1::2]),
        "producer and consumer differ",
    )
    need(
        all(r["scatter_matches"] and r["table_matches"] for r in dual.compare(routes)),
        "different consumer maps",
    )
    return [sha(layer.tobytes()) for layer in selected]


def output(logits, outputs):
    need(
        type(logits) is bytes
        and type(outputs) is int
        and outputs in (1, 2)
        and len(logits) == outputs * VOCAB * 4
        and np.isfinite(np.frombuffer(logits, "<f4")).all(),
        "invalid logit matrix",
    )
    return sha(logits)


@dataclass(frozen=True)
class Capture:
    role: str
    wall: tuple
    raw: bytes
    packet: bytes
    logits: bytes


def prepare(reference, scope, label, index, inputs, records, oracle):
    """Supply the final digest to the verifier over an independent channel."""
    need(
        type(scope) is frame.Scope
        and type(records) is tuple
        and len(records) == 6
        and all(type(x) is Capture for x in records),
        "six captures required",
    )
    anchor = scope.anchor(label, index, inputs, reference)
    waves = reader.cov.routes._reference(reference)["waves"]
    need(label in waves and index < len(waves[label]["full_shapes"]), "unknown prompt")
    ref = waves[label]
    shape = ref["full_shapes"][index]
    n, width, outputs = shape["prompt"], ref["width"], shape["logits"]
    geometry(n, width, outputs)
    need(not shape["decode"], "mixed call")
    expected_output = output(oracle, outputs)
    parent = anchor
    tip = sha(encode(["observe206", anchor, expected_output]))
    legacy = []
    for i, rec in enumerate(records):
        need(
            type(rec.role) is str and type(rec.packet) is bytes,
            "invalid role or payload",
        )
        if rec.role == "B":
            consumer, _ = split(rec.packet, n, width, outputs)
        else:
            need(not rec.packet, "observer in control")
            consumer = b""
        digest = output(rec.logits, outputs)
        need(digest == expected_output and rec.logits == oracle, "output disagreement")
        old = frame.Pass(rec.role, rec.wall, rec.raw, consumer)
        parent = old.commit(parent, i)
        tip = sha(encode([tip, parent, sha(rec.packet), digest]))
        legacy.append(old)
    return tip, parent, tuple(legacy), ref, shape, anchor


def verify(profile, reference, scope, label, index, inputs, records, oracle, expected):
    tip, parent, legacy, ref, shape, anchor = prepare(
        reference, scope, label, index, inputs, records, oracle
    )
    need(frame.valid(expected) and tip == expected, "foreign supervisor receipt")
    report = frame.verify(
        profile, reference, scope, label, index, inputs, legacy, parent
    )
    n, width, outputs = shape["prompt"], ref["width"], shape["logits"]
    binding = reader.edges.bias.device.evidence.fingerprints(anchor, label, ref, inputs)
    _, templates = reader.cov.inventory(profile, reference)
    seq = templates[reader.cov.shape_key(shape)]
    items = []
    for i, (record, old) in enumerate(zip(records, report["passes"], strict=True)):
        key = dual.ticket(sha(encode([binding, i, record.role])), label, index, ref)
        ranks = (
            compare(record.packet, n, width, outputs, key) if record.role == "B" else []
        )
        kernels, names, left = frame.cohort.events(record.raw, key, scope.track)
        edges = [
            [c, start - left, length]
            for start, length, c, *_ in kernels
            if not names[c].startswith("void im181_snapshot<")
        ]
        charges = timeline.partition(old["clock"], seq, [e[2] for e in edges], width)
        links = [
            sha(
                encode(
                    [
                        old["links"][l],
                        key,
                        sha(record.packet),
                        edges[j : j + 7],
                        ranks[l] if ranks else None,
                        sha(oracle),
                    ]
                )
            )
            for l, j in enumerate(charges["positions"][:-1])
        ]
        items.append(
            {
                "role": record.role,
                "links": links,
                "ranks": ranks,
                "charges": charges,
                "last_selection_edge": edges[charges["positions"][-1]],
                "wall_ns": old["wall_ns"],
            }
        )
    need(items[1]["ranks"] == items[3]["ranks"], "producer instability")
    deltas = []
    for c in report["comparison"]:
        trial, control = c["trial"], c["control"]
        lhs, rhs = (items[x]["charges"] for x in (trial, control))
        changes = {
            name: sum(lhs["stages_ns"][name]) - sum(rhs["stages_ns"][name])
            for name in timeline.STAGES
        }
        changes.update({k: v - rhs["rest_ns"][k] for k, v in lhs["rest_ns"].items()})
        need(sum(changes.values()) == c["changes_ns"]["span_ns"], "charge drift")
        deltas.append(
            {
                "trial": trial,
                "control": control,
                "delta_ns": changes,
                "wall_delta_ns": c["wall_delta_ns"],
            }
        )
    return {
        "sealed": tip,
        "earlier": sha(encode(report)),
        "passes": items,
        "deltas": deltas,
        "outputs": sha(oracle),
        "inline_overhead_separable": False,
        "event_loss_excluded": False,
        "device_execution_attested": False,
        "service_qualified": False,
        "training_labels": 0,
    }
