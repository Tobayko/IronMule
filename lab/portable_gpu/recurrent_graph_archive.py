"""Audit the sealed, isolated graph trials. No executable artifacts are loaded."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import recurrent_archive as previous
from . import recurrent_native_review as graph
from . import recurrent_receipts as receipts

DATA = Path(__file__).with_name("results") / "epyc-recurrent-graph-20270101.json"
PIN = "12db5a0931ecae0a59f8abfc6fd4b3ac7299fcd2e78c18ff4d192b0bd699f73c"
REPORT = "8bac9ed86d94f8cbc697d273935801bb268c6e8c370902fa64d00d82adc7b00e"
PINS = (
    "16363c82dc3bd913f1fb0f648762c1ddd97a576ff585ac2f9cc10784e5d4c8a2",
    "986c6daea45fa4d6718cf5ab8eae778f75067b85185025c5a0c7b5f0ff572949",
)


def audit(bundle, tokenizer=None):
    report = receipts.verify(bundle, PIN, lambda d, t: graph.read(d, t, anchors=PINS), tokenizer)
    graph.need(sha(encode(report)) == REPORT, "native audit drift")
    return report


def brief(report):
    rows = report["rows"]
    metrics = [v for r in rows for v in r["metrics"].values()]
    return {
        "scope": "Qwen3.5-0.8B CPU, instrumented graph, archived observations",
        "audit": REPORT, "waves": len(metrics), "requests": sum(x["requests"] for x in metrics),
        "correct": sum(x["correct"] for x in metrics),
        "all_identical": all(r["arms_identical"] for r in rows), "checks": report["checks"],
        "logical_state_bytes": {
            k: sum(row["state"][k]["gdn_state_bytes"] + row["state"][k]["conv_state_bytes"] for row in rows)
            for k in ("A", "B", "AA", "R")
        },
        "peak_state_bound_bytes": {
            k: max(row["state"][k]["bound_bytes"] for row in rows)
            for k in ("A", "B", "AA", "R")
        },
        "trials": [{
            "order": row["order"], "case": row["case"], "losses": row["regressions"],
            "seconds": {k: v["elapsed_s"] for k, v in row["metrics"].items()},
        } for row in rows],
        "vote": None, "outcome": "pause", **graph.n.p.DENY,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, help="optionally re-tokenize the recorded workload")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    with previous.tokenizer(args.gguf) as tok:
        report = audit(receipts.document(DATA, 1 << 20, PIN), tok)
    print(json.dumps(report if args.full else brief(report), indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
