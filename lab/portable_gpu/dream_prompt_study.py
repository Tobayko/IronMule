"""Reproduce the fixed-slot ablation and the forecast. Never run inference."""

import argparse
import fcntl
import os
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_cross_cost as parent
from . import dream_prompt as plan
from . import dream_prompt_feedback as feedback
from . import dream_prompt_review as grade

need = plan.need
PINS = {
    "stock": "67b3d8adaf25af4dd3bfa01ede2b2bbaf2d0a3e2d67f4da4c1459d658639bc25",
    "profile": "d64224fe326cf7575651ee440b33c5e945842cca50e66d762ea31b08a53e9644",
    "receipts": "277c3bef12f24bb7157744ba325b8caf70e2cf6ba08b8caf63c705a697eefd89",
}


def revision():
    return plan.scope("proof", "review", "feedback", "gpu", "study")


def read(mode):
    return plan.prior.sealed.read("epyc-prompt-" + mode, PINS[mode])


def checkpoints(collection, evidence):
    need(
        set(collection) == {"stock", "profile"}
        and set(evidence) == {"stock", "profile"},
        "runs",
    )
    prior = 0
    for mode in ("stock", "profile"):
        data = collection[mode]
        events = evidence[mode]
        keys = ["reference"] + [
            f"wave-{i:02}" for i in range(1, len(data["waves"]) + 1)
        ]
        values = [data["reference"], *data["waves"]]
        if mode == "stock":
            keys.insert(17, "forecast")
            values.insert(17, data["forecast"])
        keys.append("complete")
        values.append({"raw": sha(encode(data))})
        need(len(events) == len(keys), "incomplete checkpoints")
        for (k, t, pin), name, v in zip(events, keys, values, strict=True):
            need(
                k == name
                and type(t) is int
                and prior < t
                and sha(encode(v) + b"\n") == pin,
                "checkpoint order or payload",
            )
            prior = t
    need(
        collection["stock"]["reference"] == collection["profile"]["reference"]
        and collection["stock"]["cores"] == collection["profile"]["cores"],
        "comparison drift",
    )


def assess(design, tok):
    raw = {k: read(k) for k in ("stock", "profile")}
    timeline = read("receipts")
    checkpoints(raw, timeline)
    reports = {k: grade.regrade(v, design, tok, k) for k, v in raw.items()}
    result = feedback.diagnose(
        reports["stock"], reports["profile"], raw["stock"], design
    )
    return raw, timeline, {**reports, "decision": result}


def review(model, store, *, restore=False):
    parent.study.review(model, store)
    parent.remember(store)
    from ironmule.gguf_tokenizer import GgufTokenizer

    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        parents, design = plan.design(db)
        need(
            restore or all(plan.record(db, k + "_claim") for k in ("stock", "profile")),
            "unclaimed study",
        )
        version = revision()
        with closing(GgufTokenizer(str(model.resolve(strict=True)))) as tok:
            raw, timeline, result = assess(design, tok)
        need(
            version == revision() and plan.design(db) == (parents, design),
            "source drift",
        )
        fit = plan.save(db, "stock_claim", design["trial"], design, parents)
        profile = plan.save(db, "profile_claim", design["trial"], design, [fit])
        note = plan.save(
            db,
            "forecast",
            {"pin": PINS["receipts"]},
            result["stock"]["forecast"],
            [fit],
            {"receipts.json": encode(timeline) + b"\n"},
        )
        outputs = [
            plan.save(
                db,
                k,
                {"pin": PINS[k], "check": version},
                result[k],
                [start],
                {k + ".json": encode(raw[k]) + b"\n"},
            )
            for k, start in (("stock", fit), ("profile", profile))
        ]
        plan.save(db, "decision", version, result["decision"], [note, *outputs])
        db.verify()
        return result
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--restore-receipts", action="store_true")
    args = parser.parse_args()
    print(
        encode(review(args.model, args.store, restore=args.restore_receipts)).decode()
    )
