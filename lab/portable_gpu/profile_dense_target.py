"""Nominate the dominant dense decode grid after repeated low-width vetoes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import profile_dense, profile_dense_panel, profile_dream
from .profile_panel_worker import require, sha

HISTORY = {
    "j8": "01bd8b3b7e081f21ae2eec265b5530784d7a793d530ee1005433075f74fae8a6",
    "dual": "c42a6c937193ff4f8ce0008cb7084aab9c780367d0d38bf55358dcd9c0068695",
}
SEEDS = (44021, 44117)


def _records():
    for key, digest in HISTORY.items():
        data = Path(__file__).with_name("results") / f"rtx-a6000-{key}-35b-20261222.json"
        raw = data.read_bytes()
        require(sha(raw) == digest, "changed 35B service history")
        yield json.loads(raw)


def losses(records):
    """Count distinct successors and orders losing throughput, not the size of one outlier."""
    widths = ("2", "4", "8", "16", "mixed")
    observed = {k: [] for k in widths}
    evidence = set()
    for study in records:
        require(study["artifact"] not in evidence and study["orders"] == ["A,B,AA", "B,A,AA"]
                and study["columns"] == ["A", "B", "AA"] and study["seeds"] == list(SEEDS)
                and study["qualified_generations"] == 1, "invalid or repeated HTTP record")
        evidence.add(study["artifact"])
        parent, *children = study["trials"]
        require(parent["status"] == "passed" and parent["parent"] == "original" and parent["correct"] == 636
                and len(children) == 3, "missing local G1 or truncated search")
        for trial in children:
            require(trial["status"] == "veto" and trial["parent"] == "G1" and trial["correct"] == 636
                    and len(trial["measurements"]) == 2, "invalid successor evidence")
            for width in widths:
                values = []
                for order in trial["measurements"]:
                    a, b, aa = order[width]["output_tps"]
                    require(all(type(v) in (float, int) and 0 < v < 1e9 for v in (a, b, aa)), "bad throughput")
                    values.append(b / max(a, aa) - 1)
                observed[width].append(values)
    require(len(evidence) == 2, "incomplete HTTP evidence")
    return {k: dict(trials=sum(min(v) < 0 for v in rows),
                    orders=sum(n < 0 for pair in rows for n in pair),
                    worst=min(min(v) for v in rows)) for k, rows in observed.items()}


def _geometry(wave, width):
    phase = wave["phases"]["decode"]
    prefix = f"void mul_mat_vec_q<(ggml_type)8, {width}, false, false, false>("
    require(phase["unique_leader"] and phase["leader"].startswith(prefix), "unsupported leading decode symbol")
    shapes = sorted(phase["leading_shapes"], key=lambda r: r["ns"], reverse=True)
    require(len(shapes) > 1 and shapes[0]["ns"] > shapes[1]["ns"], "ambiguous dense launch")
    best = shapes[0]
    require(best["grid"] == [4096, 1, 1] and best["block"] == [32, 4, 1]
            and best["count"] == 40 * phase["batches"] and phase["batches"] == 8,
            "unsupported dense launch or layer count")
    return dict(kernel_ns=phase["leader_ns"], grid_ns=best["ns"], decode_ns=phase["sum_ns"],
                batches=phase["batches"], launches=best["count"])


def propose(capture: bytes, stock: bytes):
    """Replay the capture and build only supported variants. No HTTP authorization."""
    failures = losses(_records())
    # Multiple widths can tie. Start with the narrowest saturated width supported by this generator.
    recurring = [int(w) for w in ("2", "4") if failures[w]["trials"] == 6]
    require(recurring and min(recurring) == 2, "no repeated two-client loss")
    result = profile_dream.analyze_20261221(capture)
    require(result["archive_sha256"] == profile_dense_panel.TRACE, "wrong historical profile")
    measurements = {f"{seed}-copy{width}": _geometry(result["waves"][f"{seed}-copy{width}"], width)
                    for width in (2, 4) for seed in SEEDS}
    kernels = {name: profile_dense.generate(stock, name, dispatch=True) for name in profile_dense.MODES}
    info = dict(capture=result["archive_sha256"], studies=HISTORY, failures=failures, measurements=measurements,
                shape=[2048, 8192], samples=list(profile_dense.WIDTHS),
                variants={k: hashlib.sha256(v).hexdigest() for k, v in kernels.items()},
                serving_authorized=False, g2=False)
    return info, kernels
