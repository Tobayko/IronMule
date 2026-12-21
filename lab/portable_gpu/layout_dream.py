"""Generate a reviewable patch without modifying or executing the supplied CUDA tree."""
from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path

from ironmule import expert_layout as layout
from ironmule._experience_store import encode, sha


def run(tree, traces, output):
    name = "ggml/src/ggml-cuda/mmq.cuh"
    stock = (tree / name).read_bytes()
    if traces.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("oversized trace archive")
    raw = traces.read_bytes()
    data = json.loads(raw)
    report = layout.search(data["train"], data["holdout"])
    bits = tuple(report["bits"]) if report["emit"] else None
    candidate = layout.generate(stock, bits)
    output.mkdir(mode=0o700, exist_ok=False)
    if bits:
        patch = difflib.unified_diff(stock.decode().splitlines(True), candidate.decode().splitlines(True),
                                     fromfile=f"a/{name}", tofile=f"b/{name}")
        (output / "proposal.patch").write_text("".join(patch))
        (output / "index.cu").write_bytes(layout.device_check(bits))
    report.update(input_sha256=sha(raw), stock_sha256=sha(stock), proposed_sha256=sha(candidate))
    (output / "proposal.json").write_bytes(encode(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("traces", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.tree, args.traces, args.output), allow_nan=False))
