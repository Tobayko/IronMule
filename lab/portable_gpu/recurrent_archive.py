"""Audit the sealed 0.8B CPU campaign. No generation or service action."""

from __future__ import annotations

import argparse
import json
from contextlib import closing, nullcontext
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import recurrent_journal as journal
from . import recurrent_receipts as receipts

DATA = Path(__file__).with_name("results") / "epyc-hybrid-20270101.json"
PIN = "2ef3cc72e0dab97127c869c7382ab3b307bee5ee595b1754a842e5dbd1ad9253"
REPORT = "1893e001712f775a34ecce6c951529d0c469c9d8b18fc23c406b7ce20b3da2b4"
TRANSFER = (
    "cdc02b0df7b554db51b6b4dba7e59a8affa2af785dd04b1459401d52b420b6c2",
    "97cc00ce66e54ba763b07808aa8cc166a9034c74b334e8772034f0c91a4cd583",
)
OPTIONS = {"pin": PIN, "transfer_pins": TRANSFER}


def audit(bundle, tokenizer=None):
    """No local model is required for strict replay of the archived transcripts."""
    report = receipts.verify(bundle, PIN, lambda d, t: journal.evaluate(d, t, TRANSFER), tokenizer)
    journal.need(sha(encode(report)) == REPORT, "audit drift")
    return report


def brief(report):
    result = {}
    for key in ("unseen", "transfer"):
        phase = report[key]
        validated, constraints = phase["audit"], phase["bottlenecks"]
        waves = validated["comparisons"]
        result[key] = {
            "waves": validated["waves"], "responses": validated["observations"], "correct": validated["correct"],
            "main_triplets_identical": validated["identical"], "diagnostics_clean": validated["clean_diagnostics"],
            "ttft_regressions": constraints["regressed_first"],
            "outside_decode": constraints["first_outside_decode"],
            "calls": {arm: sum(r["arms"][arm]["calls"] for r in waves) for arm in ("A", "B", "AA")},
            "verified_extra_tokens": sum(r["arms"]["B"]["accepted"] for r in waves),
            "forecast_post_hoc": phase["forecast_post_hoc"],
            "axis_mae": {k: v["mae"] for k, v in phase["scores"]["losses"].items()},
        }
    return {"scope": "Qwen3.5-0.8B Q4_K_M, CPU only, archival replay", "audit": REPORT,
            "state": report["state"], "outcome": report["outcome"], "watcher_vote": None,
            **result, **journal.p.DENY}


def tokenizer(path):
    if path is None:
        return nullcontext()
    receipts.check_model(path)
    from ironmule.gguf_tokenizer import GgufTokenizer

    return closing(GgufTokenizer(str(path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, help="optionally verify against the exact local model tokenizer")
    parser.add_argument("--full", action="store_true", help="include each comparison, prediction and rejection")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--record", type=Path, help="write a local research branch with complete audit receipts")
    group.add_argument("--resume", type=Path, help="rebuild only from a complete, verified local research branch")
    args = parser.parse_args()
    if args.resume is not None:
        if args.gguf is not None:
            parser.error("--resume uses the verified local transcript")
        _, report = journal.resume(args.resume, **OPTIONS)
        journal.need(sha(encode(report)) == REPORT, "restored audit drift")
    else:
        bundle = receipts.document(DATA, 2 << 20, PIN)
        with tokenizer(args.gguf) as tok:
            report = audit(bundle, tok)
        if args.record is not None:
            journal.remember(args.record, bundle, **OPTIONS)
    print(json.dumps(report if args.full else brief(report), indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
