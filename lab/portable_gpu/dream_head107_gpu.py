"""Offline Q6_K exposure in the V93 full-model A6000 kernel capture.

Only explicitly typed multiply symbols count. CUPTI lacks tensor identities.
A prompt marker's row count describes the input, not the output projection.
No extrapolation to unsampled decode calls, HTTP, TTFT or attainable savings.
"""

import argparse
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from ironmule._experience_store import encode

from . import dream_coupled_gpu as v93

need = v93.need
EXPECTED = {"vec1": 71, "vec2": 66, "vec3": 12, "few1": 37, "few2": 6}


def label(symbol):
    """Match the historical ggml_type 14 specializations and launch geometry."""
    name, grid, block = symbol
    if "(ggml_type)14," not in name:
        need("q6" not in name.lower(), "unclassified Q6")
        return None
    for kind in EXPECTED:
        width = int(kind[-1])
        if kind.startswith("vec"):
            signature = f"mul_mat_vec_q<(ggml_type)14, {width}, false, false, false>"
            x = 248320 if width == 1 else 124160
        else:
            signature = f"mul_mat_q_few<(ggml_type)14, {width}, 1, false>"
            x = 15520
        if name.startswith(f"void {signature}("):
            need(grid == [x, 1, 1] and block == [32, 4, 1], "Q6 launch shape")
            return kind
    raise ValueError("unclassified Q6 specialization")


def _union(intervals):
    # v93.sweep checks nondecreasing start times before partitioning.
    end = total = 0
    for start, length, _ in intervals:
        total += max(0, start + length - max(start, end))
        end = max(end, start + length)
    return total


def exposure(span, events, labels):
    """Use U(all) minus U(other) for elapsed time exclusive to Q6_K."""
    sweep = v93.sweep(span, events, ["other"] * len(labels))
    q6 = [e for e in events if labels[e[2]]]
    rest = [e for e in events if not labels[e[2]]]
    need(q6 and all(labels[e[2]] in EXPECTED for e in q6), "unmatched Q6 marker")
    union = sweep["union_ns"]
    active = _union(q6)
    exclusive = union - _union(rest)
    need(
        _union(events) == union and 0 <= exclusive <= active <= union, "kernel coverage"
    )
    return {
        "calls": 1,
        "events": len(events),
        "span_ns": span,
        "sum_ns": sweep["sum_ns"],
        "union_ns": union,
        "multi_event_ns": sweep["multi_event_ns"],
        "uncovered_ns": span - union,
        "q6_events": len(q6),
        "q6_sum_ns": sum(e[1] for e in q6),
        "q6_union_ns": active,
        "q6_only_ns": exclusive,
        "q6_with_other_ns": active - exclusive,
    }


def _wave(row, reference, counts):
    labels = [label(s) for s in row["symbols"]]
    need(row["outside"] == {"count": 0, "duration_ns": 0}, "outside activities")
    parts = {"prefill": Counter(), "decode": Counter(), "prompt110": Counter()}
    for b in row["batches"]:
        phase = v93.capture.profile_dream._phase(b)
        need(phase in ("prefill", "decode"), "mixed marker")
        clocks = exposure(b["span_ns"], b["events"], labels)
        kinds = [labels[j] for _, _, j in b["events"] if labels[j]]
        if phase == "prefill":
            need(kinds == [f"vec{b['logits']}"], "prompt projection coverage")
        counts.update(kinds)
        parts[phase].update(clocks)
        if b["prompt"] == 110:
            need(b["logits"] == 2, "paired projection")
            parts["prompt110"].update(clocks)
    for phase in ("prefill", "decode"):
        got = parts[phase]
        want = reference["phases"][phase]
        need(
            got["calls"] == want["batches"]
            and got["events"] == want["kernels"]
            and got["sum_ns"] == want["sum_ns"]
            and got["union_ns"] == want["union_ns"]
            and got["q6_sum_ns"]
            == sum(
                ns
                for name, ns in want["by_kernel_ns"].items()
                if "(ggml_type)14," in name
            ),
            "incomplete phase",
        )
    return parts


def report(path):
    raw = v93.capture.generation_bundle._read(Path(path).absolute(), 4 << 20)
    # Verify the pinned archive before extracting any symbols, including the
    # device, GGUF, prompt identities, batch sequence and reference answers.
    original = v93.capture.profile_dream.analyze_20261221(raw)
    counts, coverage, targets = Counter(), {}, {}
    totals = {key: Counter() for key in ("prefill", "decode", "prompt110", "all")}
    with ZipFile(BytesIO(raw)) as archive:
        for key, ref in original["waves"].items():
            row = json.loads(archive.read(key + ".json"))
            parts = _wave(row, ref, counts)
            coverage[key] = {
                "profiled": len(row["batches"]),
                "full": len(row["full_shapes"]),
            }
            if parts["prompt110"]:
                targets[key] = parts["prompt110"]
            for phase, values in parts.items():
                totals[phase].update(values)
                if phase != "prompt110":
                    totals["all"].update(values)
    need(
        len(coverage) == 12
        and totals["all"]["events"] == 369399
        and counts == EXPECTED
        and totals["prompt110"]["calls"] == 12
        and len(targets) == 6
        and all(r["calls"] == 2 for r in targets.values()),
        "trace coverage",
    )
    return {
        "source": original["archive_sha256"],
        "scope": original["scope_sha256"],
        "batches": coverage,
        "decode_limit": 8,
        "launches": counts,
        "totals": totals,
        "prompt110_by_wave": targets,
        "scope_note": "Recorded markers only. Prompt110 is a subset of prefill. Copy decode is truncated.",
        "attribution": "Explicit ggml_type 14 multiply kernels. No tensor identity or causal latency attribution.",
        "http_linked": False,
        "speedup_estimate": False,
        "launch_authorized": False,
        "adopt": False,
        "g2": False,
        "performance_evidence": False,
        "serving_authorized": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(encode(report(parser.parse_args().archive)).decode())
