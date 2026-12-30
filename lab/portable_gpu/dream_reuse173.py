"""Archived 110-row MMQ chains. Limit address claims to the pinned Ampere mapping."""

import json
from collections import Counter
from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_capture143 as host
from . import dream_carry109_gpu as device
from .dream_match import need

cov = host.check.cov
SHAPE = {"prompt": 110, "logits": 2, "decode": 0}
HELPER = "void mm_ids_helper<8>("


def chains(batch, symbols):
    # V77 stores interval events, not stream IDs or parameters. Require local
    # adjacency in time, not symbol-list order or a nearest-neighbour join.
    charges = device.marker(batch, symbols)
    seq = sorted(batch["events"])
    end = 0
    names = []
    for start, length, idx in seq:
        need(start >= end and length > 0, "overlap in archived device events")
        end = start + length
        names.append(symbols[idx][0])
    need(end <= batch["span_ns"], "marker overflow")
    helpers = [i for i, name in enumerate(names) if name.startswith(HELPER)]
    need(len(helpers) == 78, "helper coverage")
    totals = Counter()
    for slot, i in enumerate(helpers):
        need(
            i + 2 < len(seq) and (slot % 2 == 0 or i == helpers[slot - 1] + 3),
            "broken chain",
        )
        family = "q5" if slot % 2 else "q4"
        prep = [880, 1, 1] if slot % 2 else [110, 4, 1]
        need(
            symbols[seq[i][2]][1:] == [[256, 1, 1], [32, 1, 1]]
            and names[i + 1].startswith("void quantize_mmq_q8_1<")
            and symbols[seq[i + 1][2]][1] == prep
            and names[i + 2].startswith(device.SPECIALIZATIONS[family + "_matrix"][0]),
            "foreign preparation",
        )
        for j, part in enumerate(("helper", "prepare", "matrix")):
            totals[f"{family}_{part}"] += seq[i + j][1]
    need(
        charges["cross_family_ns"] == 0
        and all(charges[k + "_ns"] == totals[k + "_matrix"] for k in ("q4", "q5")),
        "unmatched matrix time",
    )
    totals["uncovered"] = charges["uncovered_ns"]
    totals["other"] = charges["span_ns"] - sum(totals.values())
    need(totals["other"] >= 0, "double charging")
    return dict(totals)


def inspect(raw, reference):
    need(type(raw) is bytes and sha(raw) == cov.PROFILE, "foreign profile")
    base = cov.routes._reference(reference)
    need(base["profile"] == cov.PROFILE, "unrelated reference")
    cases = []
    totals = Counter()
    with ZipFile(BytesIO(raw)) as z:
        for label, ref in sorted(base["waves"].items()):
            wave = json.loads(z.read(label + ".json"))
            need(
                all(
                    wave[k] == ref[k]
                    for k in ("lengths", "full_shapes", "prompt_sha256", "reference")
                ),
                "foreign wave",
            )
            _, plan = host.slots.layout(
                ref["lengths"],
                [r["tokens"] for r in ref["reference"]],
                host.check.decode.FIRST[label.split("-")[-1]],
            )
            for i, (shape, batch) in enumerate(
                zip(cov.trace.calls(ref), wave["batches"], strict=True)
            ):
                need(all(batch[k] == v for k, v in shape.items()), "unmatched marker")
                if shape != SHAPE:
                    continue
                need(
                    ref["width"] == 8 and [size for _, _, size in plan[i]] == [55, 55],
                    "unexpected plan",
                )
                parts = chains(batch, wave["symbols"])
                totals.update(parts)
                cases.append(
                    {
                        "label": label,
                        "index": i,
                        "span_ns": batch["span_ns"],
                        "partition_ns": parts,
                        "events": sha(encode(batch["events"])),
                    }
                )
    need(len(cases) == 12 and len({v["label"] for v in cases}) == 6, "coverage")
    span = sum(x["span_ns"] for x in cases)
    need(span == sum(totals.values()), "missing time")
    return {
        "archive": sha(raw),
        "markers": cases,
        "span_ns": span,
        "partition_ns": dict(totals),
        "optimistic_q5_helper_deletion_speed_ratio": [span, span - totals["q5_helper"]],
        "routing_observed": False,
        "cache_observed": False,
        "host_rows_observed": False,
        "helpers_interchangeable_proven": False,
        "http_bound": None,
    }


def blocks(family, jt):
    """CTA coordinates and distinct logical 256-weight blocks per CTA.

    Conditional on V77 geometry and the pinned model. Fused Q4 has 8 row
    groups with 64 up and 64 gate rows each. Q5 Stream-K divides 11712 K
    steps exactly over 5856 CTAs, two per output tile. No CTA issue order.
    """
    need(
        type(jt) is int and 0 <= jt < 366 and family in ("q4", "q5"), "unsupported tile"
    )
    if family == "q4":
        return [(jt, y, 128 * 8) for y in range(8)]
    return [(366 * y + jt, 0, 128 * 2) for y in range(16)]
