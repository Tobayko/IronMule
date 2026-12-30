"""One bounded compiled CPU follow-up to the verified two-context diagnosis.

Default replay checks all identities and grades. Local --run compiles from
the pinned upstream CPU objects once per store. A partial study is spent.
"""

import argparse
import fcntl
import json
import os
import tempfile
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_lanes_diagnosis as parent
from . import dream_native_adapt as adapt
from . import dream_native_driver as driver
from . import dream_native_review as grade
from . import generation_bundle

pair = grade.pair
trace = grade.trace
build = trace.build
need = trace.need
tiles = adapt.tiles
ROOT = driver.BASE
LANES = "a0f6064808b2cd43ced47d8b40d6a67021d9b104831f7ee1582e748fef4efdb2"
STEPS = (
    "claim",
    "profile",
    "screen",
    "forecast",
    "validation",
    "plan",
    "application",
    "lessons",
)
KEYS = (
    "trace",
    "profile",
    "kernel",
    "panel",
    "forecast",
    "extension",
    "validation",
    "pair-plan",
    "reference",
    "candidate",
)


def sources():
    files = [
        "lab/portable_gpu/dream_native_" + part + ".py"
        for part in (
            "cpu",
            "profile",
            "tiles",
            "panel",
            "adapt",
            "pair",
            "review",
            "driver",
            "study",
        )
    ]
    files += [
        "ironmule/factual_gate.py",
        "ironmule/ggml_binary.py",
        "lab/portable_gpu/dream_lanes_review.py",
        "lab/portable_gpu/dream_lanes_diagnosis.py",
        "lab/portable_gpu/paired_35b.py",
        "ironmule/ggml_engine.py",
    ]
    return {f: sha((ROOT / f).read_bytes()) for f in files}


def digest(value):
    return type(value) is str and len(value) == 64 and len(bytes.fromhex(value)) == 32


def check_build(item, unit):
    need(
        set(item) == {"unit", "source", "binary", "objects"}
        and item["unit"] == unit
        and item["objects"] == build.OBJ_HASH
        and digest(item["binary"])
        and digest(item["source"]),
        "build record",
    )


def checks(data):
    need(set(data) == set(KEYS), "records")
    for item in ("kernel", "extension"):
        check_build(data[item], tiles.UNIT)
    check_build(data["trace"], "ggml-cpu.c")
    need(
        len(
            {data[k]["binary"] for k in ("kernel", "trace", "extension")}
            | {build.LIBS["ggml-cpu"]}
        )
        == 4,
        "reused build",
    )
    profile = data["profile"]
    need(
        encode(profile)
        == encode(
            {**grade.header(profile, data["trace"]["binary"]), "rows": profile["rows"]}
        )
        and profile["cores"] == data["reference"]["cores"],
        "profiler",
    )
    need(
        encode(data["panel"])
        == encode(
            {
                "binary": data["kernel"]["binary"],
                "reference": build.LIBS["ggml-cpu"],
                "rows": data["panel"]["rows"],
                **trace.DENY,
            }
        ),
        "screen",
    )
    need(
        encode(data["validation"])
        == encode(
            {
                "binary": data["extension"]["binary"],
                "prediction": sha(encode(data["forecast"])),
                "rows": data["validation"]["rows"],
                **trace.DENY,
            }
        ),
        "validation",
    )
    design = pair.plan(profile, data["panel"], data["forecast"], data["validation"])
    need(encode(design) == encode(data["pair-plan"]), "candidate forecast")
    return design


def read(path, pin):
    raw = generation_bundle._read(path, 1 << 20)
    need(sha(raw) == pin, "receipt digest")
    data = json.loads(raw)
    need(encode(data) + b"\n" == raw, "canonical receipt")
    checks(data)
    return data


def _records(memory, kind):
    rows = list(memory.entries(kind="native." + kind))
    need(
        len(rows) <= 1 and all(not row["imported"] for row in rows),
        "duplicate or imported stage",
    )
    return rows


def study(memory, ancestor, tokenizer, *, runner=None, receipts=None):
    existing = [_records(memory, k) for k in STEPS]
    fresh = not any(existing)
    need(fresh or all(existing), "incomplete native study")
    need(not fresh or runner or receipts, "missing native measurement")
    need(not (runner and receipts), "multiple modes")
    scope = {
        "prior": LANES,
        "sources": sources(),
        "model": trace.probe.MODEL,
        "objects": build.OBJ_HASH,
    }
    running = fresh and runner is not None
    if fresh:
        data = {} if running else receipts
    else:
        blob = memory.read_artifact(existing[-1][0]["id"], "cpu.json")
        data = json.loads(blob)
        need(
            blob == encode(data) + b"\n"
            and (receipts is None or encode(receipts) == encode(data)),
            "conflicting replay",
        )
    if not running:
        checks(data)
    previous = ancestor

    def save(kind, payload, artifacts=None):
        nonlocal previous
        need(sources() == scope["sources"], "source drift")
        artifacts = artifacts or {}
        if fresh:
            previous = memory.append(
                "native." + kind,
                scope,
                payload,
                dependencies=[previous],
                artifacts=artifacts,
            )
        else:
            rec = existing[STEPS.index(kind)][0]
            need(
                rec["scope"] == scope
                and rec["dependencies"] == [previous]
                and encode(rec["payload"]) == encode(payload)
                and rec["artifacts"] == {k: sha(v) for k, v in artifacts.items()},
                "history conflict",
            )
            previous = rec["id"]

    def invoke(phase):
        if running:
            result = runner.invoke(phase, data)
            need(not set(data).intersection(result), "overwritten records")
            data.update(result)

    save("claim", {"max_sweeps": 1, "max_expansions": 1, **trace.DENY})
    invoke("profile")
    invoke("trace")
    hot = tiles.diagnose(data["profile"])
    save("profile", hot)
    invoke("screen")
    screened = adapt.panel.review(data["panel"])
    save("screen", screened)
    proposal = adapt.propose(data["panel"])
    if running:
        data["forecast"] = proposal
    need(encode(proposal) == encode(data["forecast"]), "changed proposal")
    save("forecast", proposal)
    invoke("validation")
    selection = adapt.evaluate(data["panel"], proposal, data["validation"])
    save("validation", selection)
    design = pair.plan(data["profile"], data["panel"], proposal, data["validation"])
    if running:
        data["pair-plan"] = design
    need(encode(design) == encode(data["pair-plan"]), "changed transfer forecast")
    save("plan", design)
    invoke("reference")
    invoke("candidate")
    checks(data)
    report = grade.grade(
        design,
        data["reference"],
        data["candidate"],
        data["extension"]["binary"],
        tokenizer,
    )
    save("application", report)
    lesson = grade.lessons(
        design, data["reference"], data["candidate"], report, tokenizer
    )
    raw = encode(data) + b"\n"
    save("lessons", lesson, {"cpu.json": raw})
    memory.verify()
    return {
        "receipts": sha(raw),
        "diagnosis": hot,
        "screen": screened,
        "proposal": proposal,
        "selection": selection,
        "plan": design,
        "report": report,
        "lessons": lesson,
        **trace.DENY,
    }


def audit(model, store, *, run=False, receipts=None, pin=None):
    need(
        type(run) is bool
        and not (run and receipts)
        and (pin is None) == (receipts is None),
        "mode",
    )
    prior = parent.audit(model, store)
    need(
        prior["next_hypothesis"] == "reduce_first_call_cost"
        and prior["dispatch_alone_insufficient_both_leads"],
        "no trigger",
    )
    from ironmule.gguf_tokenizer import GgufTokenizer

    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        (anchor,) = parent.study.prior._records(db, "lanes.bound")
        need(
            anchor["scope"]["manifest"] == LANES
            and encode(anchor["payload"]) == encode(prior),
            "foreign parent",
        )
        data = read(receipts, pin) if receipts else None
        with (
            tempfile.TemporaryDirectory() as work,
            closing(GgufTokenizer(str(model.resolve(strict=True)))) as tok,
        ):
            runner = driver.Driver(model, Path(work)) if run else None
            return study(db, anchor["id"], tok, runner=runner, receipts=data)
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--store", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--receipts", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    print(
        encode(
            audit(
                args.model,
                args.store,
                run=args.run,
                receipts=args.receipts,
                pin=args.sha256,
            )
        ).decode()
    )


if __name__ == "__main__":
    main()
