"""One bounded follow-up to the archived paired-work question. Never execute a trial."""

import argparse
import fcntl
import os
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_cold as plan
from . import dream_slack_predict as meta

study = meta.study
data = study.data
PARENT = "a453049fcc4474664d9e28825bb0bb2954bad13ce230eefec0601da5e79d7a9b"


def follow_up(report, scores):
    gaps = report["two_copy_excess"]
    affected = {w["board"] for w in gaps}
    both_late = len(affected) >= 2 and all(
        all(j["minimum"]["remaining_ms"] > 0 for j in w["jobs"])
        and any(j["minimum"]["first_ms"] == 0 for j in w["jobs"])
        for w in gaps
    )
    mixed = report["mixed"]
    reversal = 0 < mixed["late_26_ends_earlier"] < mixed["opposed"]
    rejected = [
        k
        for k, v in scores.items()
        if v["supported_folds"] != v["folds"]
        or v["mae_fraction"]["nested"] >= v["mae_fraction"]["unchanged"]
    ]
    return {
        "both_end_times_bind": both_late,
        "first_does_not_determine_end": reversal,
        "unsupported_or_worse": sorted(rejected),
        "next": "trace_both_streams"
        if both_late and reversal
        else "revisit_endpoint_scope",
        "proposal": {
            "prompt_pairs": [[149, 149], [55, 26], [26, 55]],
            "events": [
                "barrier",
                "request_received",
                "prompt_ready",
                "enqueue",
                "worker_take",
                "prefill_begin",
                "prefill_end",
                "first_visible",
                "decode_end",
                "stream_end",
            ],
            "contrasts": [
                "unobserved_reference",
                "clock_only",
                "full_events",
                "unobserved_repeat",
            ],
            "required": [
                "unchanged response and dispatch",
                "two end times",
                "same prompts",
                "both orders per seed",
                "no serving decision",
            ],
            "maximum_diagnostic_sweeps": 1,
        }
        if both_late and reversal
        else None,
    }


def analyze(parent):
    study.need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "localize_first_output_delay_on_matched_g1_requests",
        "wrong question",
    )
    blocks = study.collect()
    report = study.summary(blocks)
    result = meta.evaluate(blocks)
    files = {
        "clocks.json": data.DATA.read_bytes(),
        "training.json": data.history.DATA.read_bytes(),
        "blocks.json": encode(blocks),
        "folds.json": encode(result["folds"]),
    }
    study.need(
        sha(files["clocks.json"]) == data.PIN
        and sha(files["training.json"]) == data.history.DIGEST,
        "transfer changed",
    )
    payload = {
        "post_hoc": True,
        "fresh_device": False,
        "causal_proof": False,
        "fit_for_serving": False,
        "new_gpu": False,
        "summary": report,
        "scores": result["scores"],
        "decision": follow_up(report, result["scores"]),
        "inputs": {k: sha(v) for k, v in files.items()},
        **plan.DENY,
    }
    return payload, files


def remember(store):
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        work = plan.record(db, "work")
        study.need(work is not None, "missing experience")
        payload, files = analyze(work["payload"])
        scope = {
            **plan.scope("work"),
            **{
                p.name: sha(p.read_bytes())
                for p in (
                    Path(__file__),
                    Path(meta.__file__),
                    Path(study.__file__),
                    Path(data.__file__),
                    Path(data.history.__file__),
                    Path(data.history.parent.__file__),
                    Path(data.http.__file__),
                )
            },
        }
        plan.save(db, "slack", scope, payload, [work["id"]], files)
        db.verify()
        return payload
    finally:
        os.close(fd)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--store", type=Path, required=True)
    print(encode(remember(cli.parse_args().store)).decode())
