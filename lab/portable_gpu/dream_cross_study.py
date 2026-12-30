"""Reproduce the failed claim and one corrected CPU-only FIFO experiment."""

import argparse
import fcntl
import os
from contextlib import closing
from itertools import pairwise
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_cross as plan
from . import dream_cross_feedback as policy
from . import dream_cross_review as grade
from . import dream_ready_study as parent

need = plan.need
PIN = "9d3dc61058b219f18428064caf37a3a4d5a9bdc6c7936c704cf042940345ad8a"
FORECAST = "9c528020bbcc4e9e91b6260336a041d4923f6969a3ffa6249415ef117e07ca6e"


def revision():
    return plan.scope("proof", "review", "feedback", "study")


def validate_forecast(records, raw, decision):
    # Local filesystem chronology documents order, not an external timestamp.
    note = records["note"]
    fit = decision["training"]
    boundaries = records["checkpoint_ns"]
    need(
        len(boundaries) == len(raw["waves"]) == 24
        and all(type(x) is int for x in boundaries)
        and all(a < b for a, b in pairwise(boundaries))
        and boundaries[11]
        == note["last_fit"]
        < note["saved_ns"]
        <= records["forecast_ns"]
        < boundaries[12],
        "forecast after target",
    )
    need(
        encode(note["completed"])
        == encode(
            {
                str(i + 1): sha(encode(w) + b"\n")
                for i, w in enumerate(raw["waves"][:12])
            }
        )
        and encode(note["scores"]) == encode(fit["scores"])
        and note["choice"] == fit["choice"],
        "changed fit or forecast",
    )


def recompute(design, tok):
    raw = plan.sealed.read("epyc-cross-http", PIN)
    records = plan.sealed.read("epyc-cross-forecast", FORECAST)
    report = grade.regrade(raw, design, tok)
    decision = policy.diagnose(report, design)
    need(
        not report["stopped"] and not any(decision[k] for k in plan.DENY),
        "invalid sweep",
    )
    validate_forecast(records, raw, decision)
    return raw, records, {"http": report, "decision": decision}


def review(model, store, *, restore=False):
    parent.review(model, store)
    from ironmule.gguf_tokenizer import GgufTokenizer

    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        plan.history(db, restore=restore)
        anchor, design = plan.design(db)
        need(restore or plan.record(db, "bound"), "absent trial")
        version = revision()
        with closing(GgufTokenizer(str(model.resolve(strict=True)))) as tok:
            raw, forecast, result = recompute(design, tok)
        need(
            revision() == version and plan.design(db) == (anchor, design),
            "source drift",
        )
        start = plan.save(db, "bound", design["trial"], design, [anchor])
        prior = plan.save(
            db,
            "forecast",
            {"pin": FORECAST},
            forecast["note"],
            [start],
            {"forecast.json": encode(forecast) + b"\n"},
        )
        trial = plan.save(
            db,
            "result",
            {"raw": PIN, "check": version},
            result["http"],
            [start],
            {"http.json": encode(raw) + b"\n"},
        )
        plan.save(db, "decision", version, result["decision"], [prior, trial])
        db.verify()
        return result
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--restore-receipts", action="store_true")
    args = parser.parse_args()
    print(
        encode(review(args.model, args.store, restore=args.restore_receipts)).decode()
    )
